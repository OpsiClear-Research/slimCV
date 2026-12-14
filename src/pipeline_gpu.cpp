#include "slimcv/pipeline_gpu.hpp"
#include "pipeline_gpu_detail.hpp"
#include <stdexcept>

#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
#include "checked_math.hpp"
#include "execution.hpp"
#include "gradient_nd_detail.hpp"
#include "image_gaussian.hpp"
#include "image_validation.hpp"
// On drivers without source-ordered copies the upload uses the calling
// thread's stream, never the application's legacy default stream.
#ifndef CUDA_API_PER_THREAD_DEFAULT_STREAM
#define CUDA_API_PER_THREAD_DEFAULT_STREAM 1
#endif
#include <cuda.h>
#include "../gpu/pipeline_cuda.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>
#if defined(__SSE__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace slimcv::pipeline::backend {
namespace {
using namespace cuda;
using std::size_t;
using Ops = std::span<const Transform>;
using Outputs = std::span<void* const>;

// Bound signed device strides, RGB offsets and reflection. The image engine
// separately verifies that spatial extents multiply to height*width.
bool addressable(View input) {
    return input.width && input.height <= (std::numeric_limits<int>::max()/3)/input.width;
}

bool supported_fp() {
    if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__SSE__) || defined(_M_X64)
    if (_mm_getcsr() & 0xe040) return false; // FTZ, directed rounding or DAZ
#elif defined(__aarch64__)
    std::uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    if (fpcr & (1u << 24)) return false;
#endif
    return true;
}

bool eligible(View input, std::span<const Transform> ops, View& output) {
    if (ops.empty() || !addressable(input) || !supported_fp()) return false;
    try {
        output = ImageEngine::output_spec(input, ops);
    } catch (const std::invalid_argument&) {
        return false;
    } catch (const std::overflow_error&) {
        return false;
    }
    return true;
}

Pixel pixel(DType type) {
    if (type == DType::f32) return Pixel::f32;
    if (type == DType::f64) return Pixel::f64;
    return type == DType::u8 ? Pixel::u8 : Pixel::boolean;
}
size_t size(Pixel type) {
    return type == Pixel::f32 ? sizeof(float) : type == Pixel::f64 ? sizeof(double) : 1;
}
size_t bytes(View v) { return v.width*v.height*v.channels*size(pixel(v.dtype)); }

bool disjoint(View input, std::span<const Transform> ops, View result, const void* output, const int* workers) {
    const auto dst = reinterpret_cast<std::uintptr_t>(output);
    const auto count = reinterpret_cast<std::uintptr_t>(workers);
    const auto separate = [](std::uintptr_t a, size_t n, std::uintptr_t b, size_t m) {
        return a < b ? b-a >= n : a-b >= m;
    };
    const auto writable = [&](std::uintptr_t address, size_t length, size_t alignment) {
        return address && address % alignment == 0 &&
               length-1 <= std::numeric_limits<std::uintptr_t>::max()-address &&
               separate(address, length, reinterpret_cast<std::uintptr_t>(input.data), bytes(input)) &&
               separate(address, length, reinterpret_cast<std::uintptr_t>(ops.data()), ops.size_bytes());
    };
    return writable(dst, bytes(result), size(pixel(result.dtype))) &&
           (!workers || (writable(count, sizeof(int), alignof(int)) && separate(dst, bytes(result), count, sizeof(int))));
}

struct Pass {
    Params params{};
    size_t offset = 0;
    int blocks = 0;
    unsigned shared_bytes = 0;
    bool inspect = false;
};

size_t packed_row_bytes(size_t width) {
    return (width+tile_width-1)/tile_width*sizeof(std::uint32_t);
}

enum class Kind { host, resident, prefix, branch };

struct Plan {
    cuda::Layout layout{};
    std::vector<Pass> passes;
    size_t slots[2]{}, output_bytes = 0, staging_bytes = 0;
    size_t host_offset = 0, chain_size = 0, launches = 0;
    DType output{};
    bool floating = false;

    // Share one symmetric half across axes. Only the 2D SDK folds uint8
    // normalization into the first pass's coefficients instead of its samples.
    static void gaussian_weights(std::vector<double>& weights, int radius, double sigma, bool scaled, bool fast) {
        const auto start = weights.size();
        weights.resize(start + (radius+1)*(scaled ? 2 : 1));
        auto* w = weights.data()+start;
        slimcv::detail::gaussian_half_kernel(w, radius, sigma);
        if (fast) {
            // Round once, then pack in place. Keep the next kernel aligned
            // and the last word deterministic for the bytewise upload cache.
            for (int k = 0; k <= radius; k += 2)
                w[k/2] = std::bit_cast<double>(std::array{float(w[k]), k < radius ? float(w[k+1]) : 0.0f});
            weights.resize(start+(radius+2)/2);
        } else if (scaled)
            for (int k = 0; k <= radius; ++k) w[radius+1+k] = w[k]*(1.0/255.0);
    }

    // Use the copy engine for full-width floating results. Byte outputs,
    // including packed masks, can stream directly into mapped host staging.
    bool mapped_output(bool unified) const noexcept { return unified && !floating; }

    // Pricing uses the same fusion and packing decisions, but needs only
    // the last pass and never allocates bytecode or generates coefficients.
    bool lower(View input, Ops ops, Kind kind, bool unified, std::vector<double>* weights) {
        const auto shape = input.shape();
        layout.rank = static_cast<int>(input.rank());
        layout.pixels = 1;
        for (int d = layout.rank-1; d >= 0; --d) {
            layout.extent[d] = static_cast<int>(shape[d]);
            layout.stride[d] = layout.pixels;
            layout.pixels *= layout.extent[d];
        }
        Pixel type = pixel(input.dtype);
        const bool avx = layout.rank == 2 && has_avx2();
        Pass estimate;
        Pass* last = nullptr;
        const auto begin = [&](Mode mode, Pixel intermediate) -> Pass& {
            // Resident images and branches read an external, immutable first
            // source. Size subsequent slots from the raw input before fusion.
            if (weights && (last || kind == Kind::host || kind == Kind::prefix)) {
                auto& capacity = slots[passes.size()%2];
                const auto pixels = size_t(layout.pixels)*(mode == Mode::gray ? 3u : 1u);
                capacity = std::max(capacity, pixels*size(type));
            }
            ++launches;
            if (!weights) estimate = {};
            last = weights ? &passes.emplace_back() : &estimate;
            auto& pass = *last;
            pass.blocks = (layout.pixels+block_width-1)/block_width;
            auto& p = pass.params;
            p.mode = mode;
            p.input = type;
            p.intermediate = type = intermediate;
            p.avx = avx;
            return pass;
        };
        const auto neighborhood = [&](Mode mode, Pixel promoted, int radius, bool inspect, bool fast = false) -> Pass& {
            // An inspection needs the entire rounded prefix as a linear image.
            // Otherwise replace the producer in place, retaining its source
            // slot and bytecode; no intermediate frame or extra launch.
            if (layout.rank != 2 || radius > paired_radius || inspect || !last)
                return begin(mode, promoted);
            auto& pass = *last;
            auto& p = pass.params;
            if (p.mode != Mode::point && p.mode != Mode::gray) return begin(mode, promoted);
            p.source = p.input;
            p.rgb = p.mode == Mode::gray;
            p.prefix = p.count;
            p.mode = mode;
            p.input = type;
            p.intermediate = type = promoted;
            p.radius = radius;
            const int h = layout.extent[0], w = layout.extent[1];
            pass.blocks = ((w+tile_width-1)/tile_width)*((h+tile_height-1)/tile_height);
            const int pitch = std::min(w, tile_width)+2*radius;
            const int rows = std::min(h, tile_height)*(mode == Mode::gaussian ? 2 : 1)+2*radius;
            pass.shared_bytes = static_cast<unsigned>(pitch*rows*(fast ? sizeof(float) : sizeof(double)));
            return pass;
        };
        for (const auto& t : ops) {
            const auto promoted = type == Pixel::u8 ? Pixel::f64 : type;
            if (t.op == Op::rgb2gray) {
                begin(Mode::gray, promoted);
                continue;
            }
            if (t.op == Op::sobel || t.op == Op::prewitt || t.op == Op::scharr) {
                auto& p = neighborhood(Mode::gradient, promoted, 1, false).params;
                const double outer = t.op == Op::sobel ? 0.25 : t.op == Op::prewitt ? 1.0/3.0 : 3.0/16.0;
                const double center = t.op == Op::sobel ? 0.5 : t.op == Op::prewitt ? 1.0/3.0 : 10.0/16.0;
                // Every active derivative at a tap has the same magnitude.
                // Sobel/Scharr factors are exact dyadics; Prewitt's are equal.
                for (int centers = 0; centers < layout.rank; ++centers) {
                    double factor = 1;
                    for (int j = 1; j < layout.rank; ++j) factor *= j <= centers ? center : outer;
                    p.smooth[centers] = factor;
                }
                continue;
            }
            if (t.op == Op::gaussian) {
                const int r = t.parameter <= 1e-15 ? 0 : static_cast<int>(std::floor(t.parameter*t.truncate+0.5));
                if (r) {
                    const bool scaled = layout.rank == 2 && type == Pixel::u8;
                    const bool fast = t.precision == GaussianPrecision::fast;
                    const auto start = weights ? weights->size() : 0;
                    if (weights) gaussian_weights(*weights, r, t.parameter, scaled, fast);
                    // Byte RGB conversion alone guarantees bounded doubles.
                    // A suffix (e.g. scale) can invalidate that proof.
                    const bool gray_bytes = last && last->params.mode == Mode::gray &&
                                            last->params.input == Pixel::u8 && !last->params.count;
                    const bool inspect = avx && layout.extent[1] >= 8 && type == Pixel::f64 && !gray_bytes;
                    launches += inspect;
                    for (int axis = 0; axis < layout.rank; ++axis) {
                        auto& pass = axis == 0 ? neighborhood(Mode::gaussian, promoted, r, inspect, fast)
                                               : begin(Mode::gaussian, promoted);
                        pass.offset = start;
                        pass.inspect = axis == 0 && inspect;
                        pass.params.fast = fast;
                        pass.params.axis = axis;
                        pass.params.radius = r;
                        pass.params.reflect = t.border == Border::reflect;
                        // Only the final axis has unit stride for every shape.
                        pass.params.pair_axes = axis+2 == layout.rank && r <= paired_radius;
                        if (pass.params.pair_axes) break;
                    }
                    continue;
                }
            }
            // Fuse pointwise work directly into the preceding output store.
            if (!last || last->params.count == static_cast<int>(std::size(last->params.steps)))
                begin(Mode::point, type);
            Code code;
            switch (t.op) {
            case Op::gaussian: code = Code::normalize; type = promoted; break;
            case Op::greater: code = Code::greater; type = Pixel::boolean; break;
            case Op::cast_f32: code = Code::cast; type = Pixel::f32; break;
            case Op::cast_f64: code = Code::cast; type = Pixel::f64; break;
            case Op::invert: code = Code::invert; break;
            case Op::scale: code = Code::scale; break;
            case Op::add: code = Code::add; break;
            case Op::clamp: code = Code::clamp; break;
            default: return false;
            }
            auto& p = last->params;
            p.steps[p.count++] = {t.parameter, code, type};
        }
        output = type == Pixel::boolean ? DType::boolean : type == Pixel::u8 ? DType::u8 :
                 type == Pixel::f32 ? DType::f32 : DType::f64;
        output_bytes = size_t(layout.pixels)*size(type);
        // Private prefixes can contain NaNs: only published floating results
        // need a payload check. Both kinds of device result retain byte masks.
        floating = kind != Kind::prefix && (type == Pixel::f32 || type == Pixel::f64);
        if (kind == Kind::host || kind == Kind::branch) {
            staging_bytes = output_bytes;
            if (type == Pixel::boolean) {
                const auto packed = last->shared_bytes ? layout.extent[0]*packed_row_bytes(layout.extent[1])
                    : (output_bytes+block_width-1)/block_width*(block_width/8);
                // A padded ballot can be larger than a narrow row of bytes.
                if (packed < output_bytes) {
                    last->params.pack = 1;
                    staging_bytes = packed;
                }
            } else if (floating && !unified) staging_bytes += sizeof(int);
            if (!mapped_output(unified)) {
                auto& final = slots[passes.size()%2];
                final = std::max(final, staging_bytes);
            }
        } else if (kind == Kind::resident && floating && !unified) staging_bytes = sizeof(int);
        for (auto& slot : slots) slot = (slot+255) & ~size_t{255};
        return true;
    }

    void publish(const void* staging, void* output, int& workers) const noexcept {
        const auto* host = static_cast<const unsigned char*>(staging);
        const int cap = workers;
        workers = 1;
        if (!passes.back().params.pack) {
            // Never start another team to publish a small transfer. Split
            // only large, isolated floating results, after the NaN check.
            constexpr size_t per_worker = 1024*1024;
            if (floating && cap > 1 && output_bytes >= 2*per_worker) {
                const int team = std::min(cap, static_cast<int>(std::min<size_t>(4, output_bytes/per_worker)));
                // Never split one float or double between two publishers.
                const auto lines = (output_bytes+63)/64;
                slimcv::detail::partition(lines, team, [&](size_t begin, size_t end, size_t id) {
                    const auto offset = begin*64;
                    const auto count = std::min(output_bytes, end*64)-offset;
                    std::memcpy(static_cast<unsigned char*>(output)+offset, host+offset, count);
                    if (end == lines) workers = static_cast<int>(id+1);
                });
            } else {
                std::memcpy(output, staging, output_bytes);
            }
            return;
        }
        // A ballot's low bit is the first pixel. Expand directly into the
        // caller's buffer, without a second, full-size private mask.
        static constexpr auto lanes = [] {
            std::array<std::array<unsigned char, 8>, 256> table{};
            for (unsigned bits = 0; bits < 256; ++bits)
                for (unsigned i = 0; i < 8; ++i) table[bits][i] = (bits >> i) & 1;
            return table;
        }();
        // Stencil ballots pad each row to a word. Linear ballots and full
        // tile rows can be expanded as one contiguous stream.
        const size_t width = passes.back().shared_bytes && layout.extent[1]%tile_width
                           ? size_t(layout.extent[1]) : output_bytes;
        const auto stride = packed_row_bytes(width);
        auto* dst = static_cast<unsigned char*>(output);
        for (size_t start = 0; start < output_bytes; start += width, host += stride) {
            size_t i = 0;
            for (; i+8 <= width; i += 8) std::memcpy(dst+start+i, lanes[host[i/8]].data(), 8);
            if (i < width) std::memcpy(dst+start+i, lanes[host[i/8]].data(), width-i);
        }
    }
};

#ifdef SLIMCV_CUDA_ARCH
alignas(16) constexpr unsigned char embedded_cubin[] = {
#include <slimcv_pipeline_cubin.inc>
};
#endif

// Prefer a native cubin, including on a driver older than the toolkit's PTX
// dialect. A newer GPU can JIT PTX for the latest architecture NVRTC knows.
std::unique_ptr<char[]> compile(int device_arch) {
    int count;
    if (nvrtcGetNumSupportedArchs(&count) != NVRTC_SUCCESS) return {};
    auto archs = std::make_unique_for_overwrite<int[]>(count);
    if (nvrtcGetSupportedArchs(archs.get()) != NVRTC_SUCCESS) return {};
    int arch = 0;
    for (int i = 0; i < count; ++i)
        if (archs[i] <= device_arch) arch = std::max(arch, archs[i]);
    if (!arch) return {};
    Program program;
    if (program.compile(std::to_string(arch), arch == device_arch) != NVRTC_SUCCESS) return {};
    return std::move(program.image);
}

struct Context {
    bool active = false, pushed = false;

    static bool uncaptured() {
        CUstreamCaptureStatus status;
        return cuStreamIsCapturing(CU_STREAM_PER_THREAD, &status) == CUDA_SUCCESS &&
               status == CU_STREAM_CAPTURE_STATUS_NONE;
    }
    explicit Context(CUcontext ctx) {
        CUcontext previous;
        if (!ctx || cuCtxGetCurrent(&previous) != CUDA_SUCCESS) return;
        if (previous != ctx) {
            // Switching contexts must not hide a capture on the caller's stream.
            if ((previous && !uncaptured()) || cuCtxPushCurrent(ctx) != CUDA_SUCCESS) return;
            pushed = true;
        }
        active = true;
    }
    ~Context() {
        CUcontext previous;
        if (pushed) cuCtxPopCurrent(&previous);
    }
};

bool same(const Transform& a, const Transform& b) {
    const auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
    return a.op == b.op && a.border == b.border && a.precision == b.precision &&
           bits(a.parameter) == bits(b.parameter) && bits(a.truncate) == bits(b.truncate);
}

// Leave each output a real store, even when it requests the shared prefix
// itself. No identity kernel, storage alias or extra D2D copy is needed.
size_t common_prefix(GpuBranches paths) {
    if (paths.size() == 1) return 0;
    const auto first = paths.front();
    size_t count = first.size()-1;
    for (const auto path : paths.subspan(1)) {
        count = std::min(count, path.size()-1);
        size_t i = 0;
        while (i < count && same(first[i], path[i])) ++i;
        count = i;
        if (!count) break;
    }
    return count;
}

struct CachedPlan {
    View layout{};
    std::vector<Transform> ops;
    std::vector<double> weights;
    Plan plan; // single chain, or the private common prefix of a group
    std::vector<Plan> branches;
    size_t slots[2]{}, shared_bytes = 0, staging_bytes = 0;
    bool resident = false, floating = false;
    GpuGroupStats stats;

    bool matches(View input, GpuBranches paths, bool on_device) const {
        if (ops.empty() || resident != on_device || paths.size() != (branches.empty() ? 1 : branches.size()) ||
            layout.dtype != input.dtype || layout.channels != input.channels || layout.shape() != input.shape())
            return false;
        const auto& first = branches.empty() ? plan : branches.front();
        if (first.passes.front().params.avx != (input.rank() == 2 && has_avx2())) return false;
        auto stored = ops.begin();
        for (size_t i = 0; i < paths.size(); ++i) {
            const auto path = paths[i];
            if (path.size() != (branches.empty() ? ops.size() : branches[i].chain_size) ||
                !std::equal(path.begin(), path.end(), stored, same)) return false;
            stored += path.size();
        }
        return true;
    }

    bool lower(View input, GpuBranches paths, bool unified, bool on_device) {
        layout = input;
        layout.data = nullptr;
        resident = on_device;
        const auto include = [&](Plan& part, Ops chain, Kind kind) {
            if (!part.lower(input, chain, kind, unified, &weights)) return false;
            for (size_t i = 0; i < 2; ++i) slots[i] = std::max(slots[i], part.slots[i]);
            floating |= part.floating;
            // Separate every mapped word and keep D2H status flags aligned.
            constexpr auto limit = std::numeric_limits<size_t>::max()-16;
            part.host_offset = (staging_bytes+7) & ~size_t{7};
            return slimcv::detail::try_add(part.host_offset, part.staging_bytes, limit, staging_bytes);
        };
        if (paths.size() == 1) {
            if (!include(plan, paths.front(), resident ? Kind::resident : Kind::host)) return false;
        } else {
            const auto common = common_prefix(paths);
            cost::DeviceTraffic traffic{bytes(input)};
            if (common) {
                if (!include(plan, paths.front().first(common), Kind::prefix)) return false;
                input.dtype = plan.output;
                input.channels = 1;
            }
            // A single, immutable source survives all branches. Intermediate
            // planes and D2H source slots are recycled in stream order.
            shared_bytes = (bytes(input)+255) & ~size_t{255};
            branches.resize(paths.size());
            size_t launches = plan.launches;
            for (size_t i = 0; i < paths.size(); ++i) {
                auto& branch = branches[i];
                branch.chain_size = paths[i].size();
                if (!include(branch, paths[i].subspan(common), Kind::branch) ||
                    !traffic.add(branch.output, branch.output_bytes, branch.staging_bytes)) return false;
                launches += branch.launches;
            }
            stats = {traffic.upload+traffic.payload, traffic.upload+traffic.download, common, launches};
        }
        if (unified && floating) staging_bytes += sizeof(int);
        size_t count = 0;
        for (const auto path : paths)
            if (!slimcv::detail::try_add(count, path.size(), ops.max_size(), count)) return false;
        ops.reserve(count);
        for (const auto path : paths) ops.insert(ops.end(), path.begin(), path.end());
        return true;
    }

    size_t retained() const {
        auto n = ops.capacity()*sizeof(Transform) + plan.passes.capacity()*sizeof(Pass) +
                 weights.capacity()*sizeof(double) + branches.capacity()*sizeof(Plan);
        for (const auto& branch : branches) n += branch.passes.capacity()*sizeof(Pass);
        return n;
    }
};

struct Workspace {
    CUstream stream{};
    CUevent uploaded{};
    CUdeviceptr storage{};
    void* staging = nullptr;
    size_t capacity = 0, pinned = 0;
    bool busy = false, overlapping = false, quarantined = false, unjoined_upload = false;
    CachedPlan cached;

    // A growth failure must never leave the old capacity paired with a freed
    // address. Failed frees also retire the slot rather than losing allocations
    // repeatedly on subsequent calls.
    template<class Pointer, class Free>
    void discard(Pointer& ptr, size_t& allocated, Free free) noexcept {
        allocated = 0;
        if (ptr && free(std::exchange(ptr, Pointer{})) != CUDA_SUCCESS) quarantined = true;
    }
    template<class Pointer, class Alloc, class Free>
    bool reserve(Pointer& ptr, size_t& allocated, size_t required, Alloc alloc, Free free) noexcept {
        if (required <= allocated) return true;
        discard(ptr, allocated, free);
        Pointer next;
        if (quarantined || alloc(&next, required) != CUDA_SUCCESS) return false;
        ptr = next;
        allocated = required;
        return true;
    }
    // One private allocation serves both directions: the stream consumes
    // the upload before the first kernel can write any mapped output. Keep
    // the CPU-reset NaN flag beyond *both* payloads, including narrowing casts.
    bool reserve_host(size_t required, size_t input, size_t budget) noexcept {
        const auto aligned = [](size_t n) { return (n+sizeof(int)-1) & ~(sizeof(int)-1); };
        required = aligned(required);
        if (overlapping && input && input <= budget-sizeof(int)) {
            const size_t preferred = aligned(input)+sizeof(int);
            if (preferred > std::max(pinned, required)) {
                // Extra space for ingress is optional. Keep the old staging
                // and its cached plan usable if the pinned pool is exhausted.
                void* next;
                if (cuMemAllocHost(&next, preferred) == CUDA_SUCCESS) {
                    discard(staging, pinned, cuMemFreeHost);
                    staging = next;
                    pinned = preferred;
                    return !quarantined;
                }
            }
        }
        return reserve(staging, pinned, required, cuMemAllocHost, cuMemFreeHost);
    }
    unsigned char* mapped_flag() const noexcept {
        return static_cast<unsigned char*>(staging)+(pinned-sizeof(int));
    }
    bool has_nan(bool unified) const noexcept {
        if (!cached.floating) return false;
        const auto set = [](const void* flag) {
            int value;
            std::memcpy(&value, flag, sizeof(value));
            return value != 0;
        };
        if (unified) return set(mapped_flag());
        // Without UVA each floating D2H copy carries its own status word.
        const auto failed = [&](const Plan& part) {
            return part.floating && set(static_cast<unsigned char*>(staging) +
                                        part.host_offset + part.staging_bytes - sizeof(int));
        };
        return cached.branches.empty() ? failed(cached.plan) :
               std::any_of(cached.branches.begin(), cached.branches.end(), failed);
    }
    void release() noexcept {
        discard(storage, capacity, cuMemFree);
        discard(staging, pinned, cuMemFreeHost);
        cached = {};
    }
    bool ensure_stream() noexcept {
        if (stream) return true;
        CUstream created;
        if (cuStreamCreate(&created, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) return false;
        stream = created;
        return true;
    }
    bool drain() noexcept {
        if (!unjoined_upload && cuStreamSynchronize(stream) == CUDA_SUCCESS) return true;
        quarantined = true;
        return false;
    }
    bool prepare(View input, GpuBranches paths, bool unified, bool resident, size_t pinned_budget, bool& upload) {
        // A plan prepared in isolation may first need upload space on a
        // later, overlapping lease. Never grow it for isolated submissions.
        if (cached.matches(input, paths, resident))
            return !overlapping || resident || reserve_host(0, bytes(input), pinned_budget);
        CachedPlan next;
        if (!next.lower(input, paths, unified, resident)) return false;
        const size_t weights = next.weights.size()*sizeof(double);
        // Reserve the whole-image inspection word before the first aligned weight.
        const size_t padding = weights ? sizeof(double) : 0;
        const size_t limit = std::numeric_limits<size_t>::max()-padding;
        size_t required;
        if (!slimcv::detail::try_add(next.slots[0], next.slots[1], limit, required) ||
            !slimcv::detail::try_add(required, next.shared_bytes, limit, required) ||
            !slimcv::detail::try_add(required, weights, limit, required)) return false;
        required += padding;
        // Coefficients live at the end of the allocation, independent of
        // the ping-pong frame sizes or the other operations in the chain.
        upload = weights && (required > capacity || next.weights.size() != cached.weights.size() ||
                             std::memcmp(next.weights.data(), cached.weights.data(), weights) != 0);
        if (!ensure_stream()) return false;
        if (!reserve(storage, capacity, required, cuMemAlloc, cuMemFree) ||
            !reserve_host(next.staging_bytes, resident ? 0 : bytes(input), pinned_budget)) {
            release();
            return false;
        }
        cached = std::move(next);
        return true;
    }
};

template<class... Args>
bool launch(CUstream stream, CUfunction function, int blocks, unsigned shared, const Args&... args) noexcept {
    // The driver reads these argument bytes synchronously.
    void* params[] = {const_cast<Args*>(&args)...};
    return cuLaunchKernel(function, blocks, 1, 1, block_width, 1, 1, shared,
                          stream, params, nullptr) == CUDA_SUCCESS;
}

// A resident allocation never belongs to a workspace. Its owner can disappear
// on any thread, even during another library's CUDA graph capture.
struct Buffer {
    CUdeviceptr address{};
    size_t capacity{};
    std::atomic<bool> unsafe{false};
    std::unique_ptr<Buffer> next;
};
using Allocation = std::unique_ptr<Buffer>;

enum class Status { success, failure, nan };

struct Device {
    CUdevice id{};
    CUcontext context{};
    CUmodule module{};
    CUfunction inspect{}, transform{}, stencil{}, reindex{};
    char name[256]{};
    int arch = 0;
    bool unified = false;
#if CUDA_VERSION >= 12080
    decltype(&cuMemcpyBatchAsync) batch = nullptr;
#endif
    std::once_flag initialization;
    bool ready = false;
    std::mutex mutex;
    std::condition_variable idle;
    Workspace workspaces[4];
    unsigned streams = 2;
    std::atomic<unsigned> active{0};

    std::mutex buffer_mutex;
    std::array<Allocation, 4> reusable;
    size_t victim = 0;
    Allocation deferred, quarantined;

    Device() {
        int major, minor;
        if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&id, 0) != CUDA_SUCCESS ||
            cuDeviceGetName(name, static_cast<int>(sizeof(name)), id) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, id) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, id) != CUDA_SUCCESS) return;
        if (cuDevicePrimaryCtxRetain(&context, id) != CUDA_SUCCESS) return;
        arch = 10*major + minor;
        int engines;
        if (cuDeviceGetAttribute(&engines, CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, id) == CUDA_SUCCESS && engines >= 2)
            streams = std::size(workspaces);
        int uva;
        unified = cuDeviceGetAttribute(&uva, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, id) == CUDA_SUCCESS && uva;
#if CUDA_VERSION >= 12080
        // Resolve the toolkit's ABI only on a driver that knows it. In
        // particular, CUDA 13 removed the batch's failure-index argument.
        int driver;
        void* address = nullptr;
        if (unified && cuDriverGetVersion(&driver) == CUDA_SUCCESS && driver >= CUDA_VERSION &&
            cuGetProcAddress("cuMemcpyBatchAsync", &address, CUDA_VERSION, CU_GET_PROC_ADDRESS_DEFAULT, nullptr) == CUDA_SUCCESS)
            batch = reinterpret_cast<decltype(batch)>(address);
#endif
    }
    bool load_module(const void* image) {
        CUmodule candidate;
        if (cuModuleLoadData(&candidate, image) != CUDA_SUCCESS) return false;
        if (cuModuleGetFunction(&inspect, candidate, "inspect") != CUDA_SUCCESS ||
            cuModuleGetFunction(&transform, candidate, "transform") != CUDA_SUCCESS ||
            cuModuleGetFunction(&stencil, candidate, "stencil") != CUDA_SUCCESS ||
            cuModuleGetFunction(&reindex, candidate, "reindex") != CUDA_SUCCESS) {
            cuModuleUnload(candidate);
            return false;
        }
        module = candidate;
        return true;
    }
    bool initialize(const Context& current) {
        // Capture is thread-local and transient. Check before initializing the
        // module, without caching the first caller's capture as device failure.
        if (!current.active || !Context::uncaptured()) return false;
        std::call_once(initialization, [this] {
#ifdef SLIMCV_CUDA_ARCH
            if (arch == SLIMCV_CUDA_ARCH && load_module(embedded_cubin)) {
                ready = true;
                return;
            }
#endif
            auto binary = compile(arch);
            ready = binary && load_module(binary.get());
        });
        return ready;
    }
    bool available() {
        Context current(context);
        return initialize(current);
    }
    void require(const Context& current) {
        if (!initialize(current))
            throw std::runtime_error("CUDA device or kernels unavailable, or caller is capturing a CUDA stream");
    }

    static void free_buffers(Allocation list) noexcept {
        while (list) {
            cuMemFree(list->address);
            auto next = std::move(list->next);
            list = std::move(next);
        }
    }

    // Keep a small best-fit cache, independent of live handles. No driver API
    // or stream synchronization under either the lease or the recycling lock.
    Allocation allocate(size_t required) {
        Allocation pending, result;
        {
            std::lock_guard lock(buffer_mutex);
            pending = std::move(deferred);
            Allocation* best = nullptr;
            for (auto& b : reusable)
                if (b && b->capacity >= required && b->capacity-required < required &&
                    (!best || b->capacity < (*best)->capacity)) best = &b;
            if (best) result = std::move(*best);
        }
        free_buffers(std::move(pending));
        if (result) return result;
        result = std::make_unique<Buffer>();
        auto status = cuMemAlloc(&result->address, required);
        if (status == CUDA_ERROR_OUT_OF_MEMORY) {
            // An idle cache of incompatible sizes must not strand memory
            // needed by a larger image. Live handles are never evictable.
            {
                std::lock_guard lock(buffer_mutex);
                for (auto& b : reusable) {
                    if (!b) continue;
                    b->next = std::move(pending);
                    pending = std::move(b);
                }
            }
            if (pending) {
                free_buffers(std::move(pending));
                status = cuMemAlloc(&result->address, required);
            }
        }
        if (status != CUDA_SUCCESS) throw std::runtime_error("CUDA device image allocation failed");
        result->capacity = required;
        return result;
    }

    void recycle(Allocation b) noexcept {
        if (b->unsafe.load(std::memory_order_relaxed)) {
            std::lock_guard lock(buffer_mutex);
            b->next = std::move(quarantined);
            quarantined = std::move(b);
            return;
        }
        if (b->capacity <= 64u*1024*1024) {
            std::lock_guard lock(buffer_mutex);
            for (auto& slot : reusable)
                if (!slot) {
                    slot = std::move(b);
                    return;
                }
            std::swap(reusable[victim++ % reusable.size()], b);
        }
        Context current(context);
        if (current.active && Context::uncaptured()) {
            cuMemFree(b->address);
        } else {
            std::lock_guard lock(buffer_mutex);
            b->next = std::move(deferred);
            deferred = std::move(b);
        }
    }

    ~Device() {
        if (!context) return;
        {
            Context current(context);
            if (!current.active || !Context::uncaptured()) return;
            for (auto& b : reusable) free_buffers(std::move(b));
            free_buffers(std::move(deferred));
            bool drained = true;
            for (auto& w : workspaces) {
                // The original producer's per-thread stream is not accessible
                // from here if both the event handoff and its drain failed.
                if (w.unjoined_upload || (w.quarantined && cuStreamSynchronize(w.stream) != CUDA_SUCCESS)) {
                    drained = false;
                    continue;
                }
                w.release();
                if (w.uploaded) cuEventDestroy(w.uploaded);
                if (w.stream) cuStreamDestroy(w.stream);
            }
            // An undrained stream may still reference the module and context.
            if (!drained) return;
            free_buffers(std::move(quarantined));
            if (module) cuModuleUnload(module);
        }
        cuDevicePrimaryCtxRelease(id);
    }

    Workspace* acquire(View input, GpuBranches paths, bool resident) {
        std::unique_lock lock(mutex);
        for (;;) {
            Workspace* slot = nullptr;
            for (unsigned i = 0; i < streams; ++i) {
                auto& w = workspaces[i];
                if (w.busy || w.quarantined) continue;
                if (!slot) slot = &w;
                // Preserve matching plans and their device-side coefficients
                // across changing arrival orders. Bound lock-held comparisons.
                if (paths.empty() || (w.cached.ops.size() <= 16 && w.cached.matches(input, paths, resident))) {
                    slot = &w;
                    break;
                }
            }
            if (slot) {
                slot->busy = true;
                // Snapshot contention once per lease. An isolated request
                // uses the driver upload even if a previous lease grew staging.
                slot->overlapping = active.fetch_add(1, std::memory_order_relaxed) != 0;
                return slot;
            }
            if (!active.load(std::memory_order_relaxed)) return nullptr;
            idle.wait(lock);
        }
    }

    struct Lease {
        Device& device;
        Workspace* slot;

        Lease(Device& gpu, View input, GpuBranches paths, bool resident)
            : device(gpu), slot(gpu.acquire(input, paths, resident)) {}
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() {
            if (!slot) return;
            const bool retired = slot->quarantined;
            {
                std::lock_guard guard(device.mutex);
                slot->busy = false;
                device.active.fetch_sub(1, std::memory_order_relaxed);
            }
            if (retired) device.idle.notify_all();
            else device.idle.notify_one();
        }
    };

    size_t pinned_budget() const noexcept { return 128u*1024*1024/streams; }

    bool upload(Workspace& w, View input, CUdeviceptr destination,
                CUdeviceptr weights = 0, size_t weight_bytes = 0) noexcept {
        // A resident source has a shape-only View. A coefficient miss must
        // never cause a read from the host image that was originally uploaded.
        if (!input.data && !weight_bytes) return true;
        const auto n = bytes(input);
        if (w.overlapping && !weight_bytes && n+sizeof(int) <= w.pinned) {
            // Under contention, stage independently on each private stream
            // instead of sharing the driver's pageable upload resources.
            // A failed drain can never leave the caller's memory in flight.
            std::memcpy(w.staging, input.data, n);
            return cuMemcpyHtoDAsync(destination, w.staging, n, w.stream) == CUDA_SUCCESS;
        }
        const auto* coefficients = w.cached.weights.data();
#if CUDA_VERSION >= 12080
        if (batch) {
            // Unlike a plain asynchronous upload, this explicitly consumes
            // both host sources before returning, even if a later fence fails.
            // The two destinations are disjoint; neither copy needs an event.
            CUdeviceptr dst[] = {destination, weights};
            CUdeviceptr src[] = {reinterpret_cast<CUdeviceptr>(input.data), reinterpret_cast<CUdeviceptr>(coefficients)};
            size_t sizes[] = {n, weight_bytes}, first = 0;
            const size_t skip = input.data ? 0 : 1;
            const size_t count = (weight_bytes ? 2 : 1)-skip;
            CUmemcpyAttributes attrs{};
            attrs.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL;
#if CUDA_VERSION < 13000
            size_t failed;
            return batch(dst+skip, src+skip, sizes+skip, count, &attrs, &first, 1, &failed, w.stream) == CUDA_SUCCESS;
#else
            return batch(dst+skip, src+skip, sizes+skip, count, &attrs, &first, 1, w.stream) == CUDA_SUCCESS;
#endif
        }
#endif
        if (!w.uploaded) {
            CUevent created;
            if (cuEventCreate(&created, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) return false;
            w.uploaded = created;
        }
        // cuMemcpyHtoD consumes the host source before returning, but DMA
        // from the driver's pageable staging can still be pending. Hand it
        // off to the private stream without another CPU copy or host fence.
        if ((weight_bytes && cuMemcpyHtoD(weights, coefficients, weight_bytes) != CUDA_SUCCESS) ||
            (input.data && cuMemcpyHtoD(destination, input.data, n) != CUDA_SUCCESS) ||
            cuEventRecord(w.uploaded, CU_STREAM_PER_THREAD) != CUDA_SUCCESS ||
            cuStreamWaitEvent(w.stream, w.uploaded, 0) != CUDA_SUCCESS) {
            // A partial upload is not necessarily covered by the private
            // stream's completion fence until the wait is successfully queued.
            w.unjoined_upload = cuStreamSynchronize(CU_STREAM_PER_THREAD) != CUDA_SUCCESS;
            return false;
        }
        return true;
    }

    bool submit(Workspace& w, const Plan& plan, CUdeviceptr src, CUdeviceptr result, CUdeviceptr weights) noexcept {
        const auto stream = w.stream;
        const bool mapped = !result && plan.mapped_output(unified);
        const int n = plan.layout.pixels;
        CUdeviceptr unsafe = 0;
        for (size_t i = 0; i < plan.passes.size(); ++i) {
            const auto& pass = plan.passes[i];
            const auto& p = pass.params;
            if (p.mode == Mode::gaussian && p.axis == 0) {
                unsafe = pass.inspect ? weights-sizeof(int) : 0;
                if (unsafe && (cuMemsetD32Async(unsafe, 0, 1, stream) != CUDA_SUCCESS ||
                               !launch(stream, inspect, (n+block_width-1)/block_width, 0, src, n, unsafe))) return false;
            }
            CUdeviceptr dst = w.storage + (i%2 ? 0 : w.cached.slots[0]);
            CUdeviceptr check = 0;
            if (i+1 == plan.passes.size()) {
                if (result) dst = result;
                else if (mapped) dst = reinterpret_cast<CUdeviceptr>(w.staging)+plan.host_offset;
                if (plan.floating) {
                    if (unified) {
                        check = reinterpret_cast<CUdeviceptr>(w.mapped_flag());
                    } else {
                        check = dst+plan.output_bytes;
                        if (cuMemsetD32Async(check, 0, 1, stream) != CUDA_SUCCESS) return false;
                    }
                }
            }
            if (!launch(stream, pass.shared_bytes ? stencil : transform, pass.blocks, pass.shared_bytes,
                        src, dst, plan.layout, p, weights+pass.offset*sizeof(double), unsafe, check)) return false;
            src = dst;
        }
        if (result)
            return !plan.floating || unified ||
                   cuMemcpyDtoHAsync(w.staging, src+plan.output_bytes, sizeof(int), stream) == CUDA_SUCCESS;
        return mapped || cuMemcpyDtoHAsync(static_cast<unsigned char*>(w.staging)+plan.host_offset,
                                          src, plan.staging_bytes, stream) == CUDA_SUCCESS;
    }

    bool enqueue(Workspace& w, View input, bool upload_weights, Buffer* source, Buffer* destination) noexcept {
        const auto& job = w.cached;
        const size_t weight_bytes = job.weights.size()*sizeof(double);
        const CUdeviceptr weights = w.storage+w.capacity-weight_bytes;
        const CUdeviceptr shared = w.storage+job.slots[0]+job.slots[1];
        const CUdeviceptr ingress = job.plan.passes.empty() ? shared : w.storage;
        // Reset once, never between outputs: a late clean sibling must not
        // erase an earlier NaN. The flag lies beyond the pinned upload too.
        if (unified && job.floating) std::memset(w.mapped_flag(), 0, sizeof(int));
        if (!upload(w, input, ingress, weights, upload_weights ? weight_bytes : 0)) return false;
        if (job.branches.empty())
            return submit(w, job.plan, source ? source->address : ingress, destination ? destination->address : 0, weights);
        if (!job.plan.passes.empty() && !submit(w, job.plan, ingress, shared, weights)) return false;
        for (const auto& branch : job.branches)
            if (!submit(w, branch, shared, 0, weights)) return false;
        return true;
    }

    Status run(Workspace& w, View input, GpuBranches paths, Outputs outputs, int* workers,
               Buffer* source = nullptr, Buffer* destination = nullptr, GpuGroupStats* stats = nullptr) {
        bool upload_weights = false;
        if (!w.prepare(input, paths, unified, source != nullptr, pinned_budget(), upload_weights))
            return Status::failure;
        // All potentially throwing preparation precedes the first enqueue.
        // Drain even a partially submitted chain before touching its buffers.
        const bool submitted = enqueue(w, input, upload_weights, source, destination);
        if (!w.drain()) {
            if (source) {
                source->unsafe.store(true, std::memory_order_relaxed);
                destination->unsafe.store(true, std::memory_order_relaxed);
            }
            return Status::failure;
        }
        Status status = Status::failure;
        if (submitted) {
            status = w.has_nan(unified) ? Status::nan : Status::success;
            if (status == Status::success && !source) {
                const int cap = workers && !w.overlapping && active.load(std::memory_order_relaxed) == 1 ? *workers : 1;
                int used = 1;
                for (size_t i = 0; i < outputs.size(); ++i) {
                    const auto& plan = w.cached.branches.empty() ? w.cached.plan : w.cached.branches[i];
                    int team = cap;
                    plan.publish(static_cast<unsigned char*>(w.staging)+plan.host_offset, outputs[i], team);
                    used = std::max(used, team);
                }
                if (workers) *workers = used;
                if (stats) *stats = w.cached.stats;
            }
        }
        // Keep the same total idle-workspace budget at either stream count.
        if (!submitted || w.capacity > 512u*1024*1024/streams || w.pinned > pinned_budget() ||
            w.cached.retained() > 16u*1024*1024/streams) w.release();
        return status;
    }
};

const std::shared_ptr<Device>& device() {
    static const auto instance = std::make_shared<Device>();
    return instance;
}
} // namespace

bool gpu_available() { return device()->available(); }
std::string gpu_name() { return gpu_available() ? device()->name : ""; }

bool gpu_supports(View input, std::span<const Transform> ops) {
    View result;
    return eligible(input, ops, result) && gpu_available();
}

cost::DeviceCost gpu_cost(View input, GpuBranches paths) {
    if (!addressable(input)) return {};
    ir::Environment env;
    if (!env.held) return {};
    cost::DeviceTraffic traffic{bytes(input)};
    size_t launches = 0;
    double operations = 0;
    const auto count = [&](View source, Ops ops, Kind kind) {
        Plan part;
        if (!part.lower(source, ops, kind, true, nullptr)) return false;
        launches += part.launches;
        for (const auto& t : ops) {
            if (t.op == Op::gaussian) operations += describe(t).ops_per_pixel*0.5*source.rank();
            else if (t.op == Op::sobel || t.op == Op::scharr || t.op == Op::prewitt) {
                if (source.rank() == 1) operations += source.dtype == DType::u8 ? 3 : 1;
                else if (source.rank() == 2) operations += describe(t).ops_per_pixel;
                else operations += 2.0*source.rank()*slimcv::detail::gradient_nd_taps(source.rank());
            } else operations += describe(t).ops_per_pixel;
        }
        if (kind != Kind::prefix) return traffic.add(part.output, part.output_bytes, part.staging_bytes);
        input.dtype = part.output;
        input.channels = 1;
        return true;
    };
    const auto original = input.dtype;
    const auto common = common_prefix(paths);
    if (common && !count(input, paths.front().first(common), Kind::prefix)) return {};
    for (const auto path : paths)
        if (!count(input, path.subspan(common), Kind::branch)) return {};
    return cost::device_cost(original, traffic, operations*input.height*input.width, launches);
}

static bool run_host(View input, GpuBranches paths, Outputs outputs, int* workers, GpuGroupStats* stats = nullptr) {
    auto& gpu = *device();
    Context current(gpu.context);
    if (!gpu.initialize(current)) return false;
    Device::Lease lease(gpu, input, paths, false);
    return lease.slot && gpu.run(*lease.slot, input, paths, outputs, workers, nullptr, nullptr, stats) == Status::success;
}

bool gpu_run_group(View input, GpuBranches paths, Outputs outputs, int& workers, GpuGroupStats& stats) {
    return addressable(input) && supported_fp() && run_host(input, paths, outputs, &workers, &stats);
}

bool gpu_run(View input, std::span<const Transform> ops, void* output, int* workers) {
    View result;
    return eligible(input, ops, result) && disjoint(input, ops, result, output, workers) &&
           run_host(input, {&ops, 1}, {&output, 1}, workers);
}
} // namespace slimcv::pipeline::backend

namespace slimcv::pipeline {

struct DeviceImage::Storage {
    View layout;
    std::shared_ptr<backend::Device> owner;
    backend::Allocation buffer;

    Storage(View spec, const std::shared_ptr<backend::Device>& gpu, std::size_t size)
        : layout(spec), owner(gpu), buffer(gpu->allocate(size)) {}
    ~Storage() { owner->recycle(std::move(buffer)); }
};

const DeviceImage::Storage& DeviceImage::storage() const {
    if (!storage_) throw std::invalid_argument("empty device image");
    return *storage_;
}

View DeviceImage::layout() const { return storage().layout; }
int DeviceImage::device() const { return storage().owner->id; }

DeviceImage DeviceImage::upload(View input) {
    const auto spec = ImageEngine::output_spec(input, {});
    if (!backend::addressable(spec)) throw std::overflow_error("image too large for CUDA indexing");
    const auto& gpu = backend::device();
    backend::Context current(gpu->context);
    gpu->require(current);
    backend::Device::Lease lease(*gpu, input, {}, true);
    const auto n = backend::bytes(spec);
    if (!lease.slot || !lease.slot->ensure_stream() ||
        (lease.slot->overlapping && !lease.slot->reserve_host(0, n, gpu->pinned_budget())))
        throw std::runtime_error("CUDA upload stream unavailable");
    auto image = std::make_shared<Storage>(spec, gpu, n);
    // An upload may return before the driver's DMA finishes. The
    // returned image must be ready for use on *any* thread or private stream.
    const bool copied = gpu->upload(*lease.slot, input, image->buffer->address);
    if (!lease.slot->drain()) {
        image->buffer->unsafe.store(true, std::memory_order_relaxed);
        throw std::runtime_error("CUDA upload synchronization failed");
    }
    if (!copied) throw std::runtime_error("CUDA image upload failed");
    return DeviceImage(std::move(image));
}

DeviceImage DeviceImage::run(std::span<const Transform> ops) const {
    const auto& src = storage();
    if (ops.empty()) throw std::invalid_argument("expected a nonempty device transform chain");
    if (!backend::supported_fp())
        throw std::runtime_error("CUDA transforms require round-to-nearest without denormal flushing");
    const auto result = ImageEngine::infer_layout(src.layout, ops);
    const auto& gpu = src.owner;
    backend::Context current(gpu->context);
    gpu->require(current);
    const bool floating = result.dtype == DType::f32 || result.dtype == DType::f64;
    const auto n = backend::bytes(result)+(!gpu->unified && floating ? sizeof(int) : 0);
    // Queue before allocating so waiting callers consume no extra device space.
    const backend::GpuBranches paths{&ops, 1};
    backend::Device::Lease lease(*gpu, src.layout, paths, true);
    if (!lease.slot) throw std::runtime_error("CUDA transform stream unavailable");
    auto dst = std::make_shared<Storage>(result, gpu, n);
    const auto status = gpu->run(*lease.slot, src.layout, paths, {}, nullptr, src.buffer.get(), dst->buffer.get());
    if (status == backend::Status::nan)
        throw std::runtime_error("CUDA cannot preserve NaN payloads in floating-point results");
    if (status != backend::Status::success) throw std::runtime_error("CUDA image transform failed");
    return DeviceImage(std::move(dst));
}

DeviceImage DeviceImage::crop(std::size_t top, std::size_t left, std::size_t height, std::size_t width,
                              DihedralOp orientation) const {
    const auto& src = storage();
    auto shape = src.layout.shape();
    const auto rank = src.layout.rank();
    if (rank < 2) throw std::invalid_argument("CUDA plane operations require at least two spatial axes");
    const auto h = shape[rank-2], w = shape[rank-1];
    if (!height || height > h || top > h-height || !width || width > w || left > w-width)
        throw std::invalid_argument("CUDA crop must be nonempty and within the image");
    if (orientation < DihedralOp::identity || orientation > DihedralOp::rotate_270_cw)
        throw std::invalid_argument("EXIF orientation must be in 1..8");
    const auto& gpu = src.owner;
    backend::Context current(gpu->context);
    gpu->require(current);
    if (height == h && width == w && orientation == DihedralOp::identity) return *this;

    const bool flip_y = orientation == DihedralOp::rotate_180 || orientation == DihedralOp::flip_v ||
                        orientation == DihedralOp::rotate_90_cw || orientation == DihedralOp::transverse;
    const bool flip_x = orientation == DihedralOp::flip_h || orientation == DihedralOp::rotate_180 ||
                        orientation == DihedralOp::transverse || orientation == DihedralOp::rotate_270_cw;
    const auto origin = (top+(flip_y ? height-1 : 0))*w + left+(flip_x ? width-1 : 0);
    int row = flip_y ? -int(w) : int(w), col = flip_x ? -1 : 1;
    if (orientation >= DihedralOp::transpose) {
        std::swap(height, width);
        std::swap(row, col);
    }
    shape[rank-2] = height;
    shape[rank-1] = width;
    const auto result = View::from_shape(nullptr, {shape.data(), rank}, src.layout.dtype, src.layout.channels);
    // Upload bounded the whole image by INT_MAX/3 pixels. Each signed
    // stride walks within one plane, including for interleaved RGB.
    const backend::cuda::PlaneMap map{int(result.height*result.width), int(width), int(height), int(h*w),
                                      int(origin), row, col, int(result.channels), int(backend::size(backend::pixel(result.dtype)))};
    backend::Device::Lease lease(*gpu, src.layout, {}, true);
    if (!lease.slot || !lease.slot->ensure_stream()) throw std::runtime_error("CUDA reindex stream unavailable");
    auto dst = std::make_shared<Storage>(result, gpu, backend::bytes(result));
    constexpr auto block = backend::cuda::block_width;
    const bool submitted = backend::launch(lease.slot->stream, gpu->reindex, (map.pixels+block-1)/block, 0,
                                           src.buffer->address, dst->buffer->address, map);
    if (!lease.slot->drain()) {
        src.buffer->unsafe.store(true, std::memory_order_relaxed);
        dst->buffer->unsafe.store(true, std::memory_order_relaxed);
        throw std::runtime_error("CUDA reindex synchronization failed");
    }
    if (!submitted) throw std::runtime_error("CUDA reindex failed");
    return DeviceImage(std::move(dst));
}

void DeviceImage::download_into(std::span<std::byte> output) const {
    const auto& src = storage();
    if (output.size() != backend::bytes(src.layout))
        throw std::invalid_argument("device image download has unexpected byte count");
    slimcv::detail::check_image_buffers(this, sizeof(*this), alignof(DeviceImage), output.data(), output.size(),
                                         backend::size(backend::pixel(src.layout.dtype)));
    backend::Context current(src.owner->context);
    src.owner->require(current);
    // The driver completes device-to-host copies before returning, including
    // for pageable storage. There is no intermediate host image.
    if (cuMemcpyDtoH(output.data(), src.buffer->address, output.size()) != CUDA_SUCCESS)
        throw std::runtime_error("CUDA image download failed");
}
} // namespace slimcv::pipeline

#else
namespace slimcv::pipeline::backend {
bool gpu_available() { return false; }
std::string gpu_name() { return {}; }
bool gpu_supports(View, std::span<const Transform>) { return false; }
bool gpu_run(View, std::span<const Transform>, void*, int*) { return false; }
cost::DeviceCost gpu_cost(View, GpuBranches) { return {}; }
bool gpu_run_group(View, GpuBranches, std::span<void* const>, int&, GpuGroupStats&) { return false; }
} // namespace slimcv::pipeline::backend

namespace slimcv::pipeline {
[[noreturn]] static void cuda_disabled() {
    throw std::runtime_error("SlimCV was built without CUDA support; configure with SLIMCV_CUDA=ON");
}

DeviceImage DeviceImage::upload(View) { cuda_disabled(); }
View DeviceImage::layout() const { cuda_disabled(); }
int DeviceImage::device() const { cuda_disabled(); }
DeviceImage DeviceImage::run(std::span<const Transform>) const { cuda_disabled(); }
DeviceImage DeviceImage::crop(std::size_t, std::size_t, std::size_t, std::size_t, DihedralOp) const { cuda_disabled(); }
void DeviceImage::download_into(std::span<std::byte>) const { cuda_disabled(); }
} // namespace slimcv::pipeline
#endif

namespace slimcv::pipeline {
DeviceImage DeviceImage::orient(DihedralOp orientation) const {
    const auto view = layout();
    if (view.rank() < 2) throw std::invalid_argument("CUDA plane operations require at least two spatial axes");
    return crop(0, 0, view.shape()[view.rank()-2], view.width, orientation);
}

Image DeviceImage::download() const {
    Image result(layout(), Image::Uninitialized{});
    download_into({static_cast<std::byte*>(result.data()), ImageEngine::byte_size(result.view())});
    return result;
}
} // namespace slimcv::pipeline
