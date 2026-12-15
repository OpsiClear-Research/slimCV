#include "slimcv/pipeline_gpu.hpp"
#include "slimcv/gpu_kernels.hpp"
#include "pipeline_gpu_detail.hpp"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace slimcv::pipeline::backend {
namespace {
std::size_t vk_dtype_bytes(DType t) noexcept {
    return t == DType::f32 ? sizeof(float) : t == DType::f64 ? sizeof(double) : 1;
}

bool vulkan_run_group(View input, GpuBranches paths, std::span<void* const> outputs, int& workers, GpuGroupStats& stats) {
    if (paths.empty() || outputs.size() != paths.size()) return false;
    std::vector<View> specs(paths.size());
    for (std::size_t i = 0; i < paths.size(); ++i) {
        if (!vulkan_supports(input, paths[i])) return false;
        try {
            specs[i] = ImageEngine::output_spec(input, paths[i]);
        } catch (...) {
            return false;
        }
        if (!outputs[i]) return false;
    }
    if (paths.size() == 1) {
        if (!vulkan_run(input, paths[0], outputs[0])) return false;
        workers = 1;
        const std::size_t in_b = input.height * input.width * input.channels * vk_dtype_bytes(input.dtype);
        const std::size_t out_b = specs[0].height * specs[0].width * specs[0].channels * vk_dtype_bytes(specs[0].dtype);
        stats = {in_b + out_b, in_b + out_b, 0, paths[0].size()};
        return true;
    }
    std::vector<std::vector<std::byte>> staged(paths.size());
    std::size_t total_out = 0;
    std::size_t launches = 0;
    for (std::size_t i = 0; i < paths.size(); ++i) {
        const std::size_t out_b = specs[i].height * specs[i].width * specs[i].channels * vk_dtype_bytes(specs[i].dtype);
        staged[i].resize(out_b);
        if (!vulkan_run(input, paths[i], staged[i].data())) return false;
        total_out += out_b;
        launches += paths[i].size();
    }
    for (std::size_t i = 0; i < paths.size(); ++i) {
        if (!staged[i].empty()) std::memcpy(outputs[i], staged[i].data(), staged[i].size());
    }
    workers = 1;
    const std::size_t in_b = input.height * input.width * input.channels * vk_dtype_bytes(input.dtype);
    stats = {in_b + total_out, in_b + total_out, 0, launches};
    return true;
}
} // namespace
} // namespace slimcv::pipeline::backend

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
#include <complex>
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
           bits(a.parameter) == bits(b.parameter) && bits(a.truncate) == bits(b.truncate) &&
           a.binary_op == b.binary_op && a.aux_a == b.aux_a && a.aux_b == b.aux_b &&
           a.aux_dtype == b.aux_dtype && a.aux_order == b.aux_order && bits(a.aux_cval) == bits(b.aux_cval);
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
    CUmodule module{}, dag_ext_module{};
    CUfunction inspect{}, transform{}, stencil{}, reindex{};
    CUfunction remap_2d{}, box_iir_strip{}, parabolic_line{}, sgm_pass{}, tiled_knn_l2_popcnt{}, gmg_rb_smooth{};
    CUfunction dag_cast_f64{}, dag_check_nan{}, dag_box_axis{}, dag_integral_axis{}, dag_binary_pointwise{};
    std::once_flag dag_ext_once;
    bool dag_ext_ready = false;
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
            cuModuleGetFunction(&reindex, candidate, "reindex") != CUDA_SUCCESS ||
            cuModuleGetFunction(&remap_2d, candidate, "remap_2d_kernel") != CUDA_SUCCESS ||
            cuModuleGetFunction(&box_iir_strip, candidate, "box_iir_strip_kernel") != CUDA_SUCCESS ||
            cuModuleGetFunction(&parabolic_line, candidate, "parabolic_line_kernel") != CUDA_SUCCESS ||
            cuModuleGetFunction(&sgm_pass, candidate, "sgm_pass_kernel") != CUDA_SUCCESS ||
            cuModuleGetFunction(&tiled_knn_l2_popcnt, candidate, "tiled_knn_l2_popcnt_kernel") != CUDA_SUCCESS ||
            cuModuleGetFunction(&gmg_rb_smooth, candidate, "gmg_rb_smooth_kernel") != CUDA_SUCCESS) {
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
    bool ensure_dag_ext(const Context& current) {
        if (!initialize(current)) return false;
        std::call_once(dag_ext_once, [this] {
            static constexpr const char dag_ext_src[] = R"CUDA(
enum class DagPixel : int { u8 = 0, f32 = 1, f64 = 2, boolean = 3 };
__device__ double dag_load(const void* src, int type, int i) {
    if (type == 1) return double(static_cast<const float*>(src)[i]);
    if (type == 2) return static_cast<const double*>(src)[i];
    const unsigned char x = static_cast<const unsigned char*>(src)[i];
    return type == 3 ? double(x != 0) : double(x);
}
__device__ int dag_boundary(int x, int size, int reflect) {
    if (unsigned(x) < unsigned(size)) return x;
    if (!reflect) return x < 0 ? 0 : size - 1;
    if (size <= 1) return 0;
    x %= 2 * size;
    if (x < 0) x += 2 * size;
    return x < size ? x : 2 * size - 1 - x;
}
__device__ bool dag_isfinite(double x) {
    return (__double_as_longlong(x) & 0x7ff0000000000000LL) != 0x7ff0000000000000LL;
}
extern "C" __global__ void dag_cast_f64_kernel(const void* src, double* dst, int in_type, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = dag_load(src, in_type, i);
}
extern "C" __global__ void dag_check_nan_kernel(const void* buf, int type, int n, int* nan_flag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const double v = dag_load(buf, type, i);
        if (v != v) atomicExch(nan_flag, 1);
    }
}
extern "C" __global__ void dag_box_axis_kernel(
    const void* src, void* dst, int in_type, int out_type,
    int outer, int len, int inner, int radius, int reflect, int* nan_flag) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = outer * len * inner;
    if (radius <= 0) {
        if (idx >= total) return;
        const double v = dag_load(src, in_type, idx);
        if (v != v) atomicExch(nan_flag, 1);
        if (out_type == 1) static_cast<float*>(dst)[idx] = float(v);
        else static_cast<double*>(dst)[idx] = v;
        return;
    }
    const double inv_win = 1.0 / double(2 * radius + 1);
    if (radius <= 64) {
        if (idx >= total) return;
        const int col = idx % inner;
        const int pos = (idx / inner) % len;
        const int o = idx / (len * inner);
        const int base = o * len * inner + col;
        double sum = 0.0;
        for (int k = -radius; k <= radius; ++k) {
            const int m = dag_boundary(pos + k, len, reflect);
            sum += dag_load(src, in_type, base + m * inner);
        }
        const double val = sum * inv_win;
        if (out_type == 1) {
            const float fv = float(val);
            if (fv != fv) atomicExch(nan_flag, 1);
            static_cast<float*>(dst)[idx] = fv;
        } else {
            if (val != val) atomicExch(nan_flag, 1);
            static_cast<double*>(dst)[idx] = val;
        }
        return;
    }
    const int num_lines = outer * inner;
    if (idx >= num_lines || len <= 0) return;
    const int base = (idx / inner) * (len * inner) + (idx % inner);
    bool finite = true;
    for (int p = 0; p < len; ++p) {
        if (!dag_isfinite(dag_load(src, in_type, base + p * inner))) { finite = false; break; }
    }
    if (finite) {
        double sum = 0.0;
        for (int k = -radius; k <= radius; ++k) {
            sum += dag_load(src, in_type, base + dag_boundary(k, len, reflect) * inner);
        }
        for (int p = 0; p < len; ++p) {
            const double val = sum * inv_win;
            if (out_type == 1) {
                const float fv = float(val);
                if (fv != fv) atomicExch(nan_flag, 1);
                static_cast<float*>(dst)[base + p * inner] = fv;
            } else {
                if (val != val) atomicExch(nan_flag, 1);
                static_cast<double*>(dst)[base + p * inner] = val;
            }
            if (p + 1 < len) {
                sum += dag_load(src, in_type, base + dag_boundary(p + 1 + radius, len, reflect) * inner)
                     - dag_load(src, in_type, base + dag_boundary(p - radius, len, reflect) * inner);
            }
        }
    } else {
        for (int p = 0; p < len; ++p) {
            double sum = 0.0;
            for (int k = -radius; k <= radius; ++k) {
                sum += dag_load(src, in_type, base + dag_boundary(p + k, len, reflect) * inner);
            }
            const double val = sum * inv_win;
            if (out_type == 1) {
                const float fv = float(val);
                if (fv != fv) atomicExch(nan_flag, 1);
                static_cast<float*>(dst)[base + p * inner] = fv;
            } else {
                if (val != val) atomicExch(nan_flag, 1);
                static_cast<double*>(dst)[base + p * inner] = val;
            }
        }
    }
}
extern "C" __global__ void dag_integral_axis_kernel(
    const void* src, double* dst, int in_type, int outer, int len, int inner, int* nan_flag) {
    const int line = blockIdx.x * blockDim.x + threadIdx.x;
    if (line >= outer * inner || len <= 0) return;
    const int base = (line / inner) * (len * inner) + (line % inner);
    double sum = dag_load(src, in_type, base);
    if (sum != sum) atomicExch(nan_flag, 1);
    dst[base] = sum;
    for (int q = 1; q < len; ++q) {
        sum += dag_load(src, in_type, base + q * inner);
        if (sum != sum) atomicExch(nan_flag, 1);
        dst[base + q * inner] = sum;
    }
}
extern "C" __global__ void dag_binary_pointwise_kernel(
    const void* src, const void* aux, void* dst,
    int in_type, int aux_type, int out_type, int bop, int n, int* nan_flag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double a = dag_load(src, in_type, i);
    const double b = dag_load(aux, aux_type, i);
    double res = a;
    if (bop == 0) res = a - b;
    else if (bop == 1) res = a * b;
    else if (bop == 2) res = a / b;
    else if (bop == 3) res = (a != a || b != b) ? __longlong_as_double(0x7ff8000000000000LL) : (a < b ? a : b);
    else res = (a != a || b != b) ? __longlong_as_double(0x7ff8000000000000LL) : (a > b ? a : b);
    if (out_type == 1) {
        const float fv = float(res);
        if (fv != fv) atomicExch(nan_flag, 1);
        static_cast<float*>(dst)[i] = fv;
    } else {
        if (res != res) atomicExch(nan_flag, 1);
        static_cast<double*>(dst)[i] = res;
    }
}
)CUDA";
            int arch_count = 0;
            int compile_arch = arch;
            if (nvrtcGetNumSupportedArchs(&arch_count) == NVRTC_SUCCESS && arch_count > 0) {
                auto archs = std::make_unique_for_overwrite<int[]>(arch_count);
                if (nvrtcGetSupportedArchs(archs.get()) == NVRTC_SUCCESS) {
                    int best_arch = 0;
                    for (int i = 0; i < arch_count; ++i)
                        if (archs[i] <= arch) best_arch = std::max(best_arch, archs[i]);
                    if (best_arch > 0) compile_arch = best_arch;
                }
            }
            const auto target = "--gpu-architecture=compute_" + std::to_string(compile_arch);
            const char* options[] = {target.c_str(), "--std=c++14", "--fmad=false", "--ftz=false",
                                     "--prec-div=true", "--prec-sqrt=true"};
            nvrtcProgram prog{};
            if (nvrtcCreateProgram(&prog, dag_ext_src, "slimcv_dag_ext.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) return;
            struct Guard { nvrtcProgram p; ~Guard() { if (p) nvrtcDestroyProgram(&p); } } guard{prog};
            if (nvrtcCompileProgram(prog, static_cast<int>(std::size(options)), options) != NVRTC_SUCCESS) return;
            size_t ptx_sz = 0;
            if (nvrtcGetPTXSize(prog, &ptx_sz) != NVRTC_SUCCESS || !ptx_sz) return;
            auto ptx = std::make_unique_for_overwrite<char[]>(ptx_sz);
            if (nvrtcGetPTX(prog, ptx.get()) != NVRTC_SUCCESS) return;
            CUmodule mod{};
            if (cuModuleLoadData(&mod, ptx.get()) != CUDA_SUCCESS) return;
            if (cuModuleGetFunction(&dag_cast_f64, mod, "dag_cast_f64_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&dag_check_nan, mod, "dag_check_nan_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&dag_box_axis, mod, "dag_box_axis_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&dag_integral_axis, mod, "dag_integral_axis_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&dag_binary_pointwise, mod, "dag_binary_pointwise_kernel") != CUDA_SUCCESS) {
                cuModuleUnload(mod);
                return;
            }
            dag_ext_module = mod;
            dag_ext_ready = true;
        });
        return dag_ext_ready;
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
            if (dag_ext_module) cuModuleUnload(dag_ext_module);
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
struct ScopedDeviceMem {
    CUdeviceptr ptr{};
    ScopedDeviceMem() = default;
    ScopedDeviceMem(const ScopedDeviceMem&) = delete;
    ScopedDeviceMem& operator=(const ScopedDeviceMem&) = delete;
    ~ScopedDeviceMem() { if (ptr) cuMemFree(ptr); }
    bool alloc(size_t n) noexcept {
        if (ptr) { cuMemFree(ptr); ptr = 0; }
        return cuMemAlloc(&ptr, n ? n : 4) == CUDA_SUCCESS;
    }
};

struct YvvHostPlan {
    double a1 = 0.0, a2 = 0.0, a3 = 0.0, B = 1.0, M[9]{};
};

bool solve_9x9_host(double A[9][9], double b[9], double x[9]) noexcept {
    for (int col = 0; col < 9; ++col) {
        int piv = col;
        double best = std::abs(A[col][col]);
        for (int row = col + 1; row < 9; ++row) {
            const double val = std::abs(A[row][col]);
            if (val > best) { best = val; piv = row; }
        }
        if (best <= 1e-30) return false;
        if (piv != col) {
            for (int c = col; c < 9; ++c) std::swap(A[col][c], A[piv][c]);
            std::swap(b[col], b[piv]);
        }
        const double inv = 1.0 / A[col][col];
        for (int row = col + 1; row < 9; ++row) {
            const double factor = A[row][col] * inv;
            if (factor == 0.0) continue;
            for (int c = col; c < 9; ++c) A[row][c] -= factor * A[col][c];
            b[row] -= factor * b[col];
        }
    }
    for (int row = 8; row >= 0; --row) {
        double sum = b[row];
        for (int c = row + 1; c < 9; ++c) sum -= A[row][c] * x[c];
        x[row] = sum / A[row][row];
    }
    return true;
}

YvvHostPlan make_yvv_host_plan(double sigma) noexcept {
    const std::complex<double> d0(1.41650, 1.00829);
    const double d2 = 1.86543;
    const std::complex<double> l0 = std::log(d0);
    const double l2 = std::log(d2);
    const double target_var = sigma * sigma;
    double u = 2.0 / sigma;
    for (int iter = 0; iter < 14; ++iter) {
        const std::complex<double> p0 = std::exp(-u * l0);
        const double p2 = std::exp(-u * l2);
        const std::complex<double> om0 = 1.0 - p0;
        const double om2 = 1.0 - p2;
        const double var = 2.0 * (2.0 * p0 / (om0 * om0)).real() + (2.0 * p2 / (om2 * om2));
        const double dvar = 2.0 * (-l0 * p0 * 2.0 * (1.0 + p0) / (om0 * om0 * om0)).real() +
                            (-l2 * p2 * 2.0 * (1.0 + p2) / (om2 * om2 * om2));
        if (std::abs(dvar) <= 1e-30) break;
        const double step = (var - target_var) / dvar;
        u -= step;
        if (u <= 1e-12) u = 1e-12;
        if (std::abs(step) <= 1e-13 * u) break;
    }
    const std::complex<double> p0 = std::exp(-u * l0);
    const std::complex<double> p1 = std::conj(p0);
    const double p2 = std::exp(-u * l2);
    YvvHostPlan plan;
    plan.a1 = (p0 + p1 + p2).real();
    plan.a2 = -(p0 * p1 + p0 * p2 + p1 * p2).real();
    plan.a3 = (p0 * p1 * p2).real();
    plan.B = 1.0 - (plan.a1 + plan.a2 + plan.a3);
    const double A_shift[3][3] = {{plan.a1, plan.a2, plan.a3}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    const double a[3] = {plan.a1, plan.a2, plan.a3};
    double K[9][9]{}, rhs[9]{};
    for (int c = 0; c < 3; ++c) {
        K[c][c] = 1.0;
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j) K[c][k * 3 + j] -= a[k] * A_shift[j][c];
        rhs[c] = (c == 0) ? plan.B : 0.0;
        K[3 + c][3 + c] = 1.0;
        for (int j = 0; j < 3; ++j) K[3 + c][j] -= A_shift[j][c];
        K[6 + c][6 + c] = 1.0;
        for (int j = 0; j < 3; ++j) K[6 + c][3 + j] -= A_shift[j][c];
    }
    solve_9x9_host(K, rhs, plan.M);
    return plan;
}
bool has_cycle4_op(Ops ops) noexcept {
    return std::any_of(ops.begin(), ops.end(), [](const Transform& t) { return t.op >= Op::box_filter; });
}

bool cuda_chain_supported(View input, Ops ops, View& out_spec, size_t* widest_pixel = nullptr) {
    if (!eligible(input, ops, out_spec)) return false;
    if (!widest_pixel && !has_cycle4_op(ops)) return true;
    DType cur = input.dtype;
    for (const auto& t : ops) {
        switch (t.op) {
        case Op::rgb2gray:
        case Op::gaussian:
        case Op::sobel:
        case Op::prewitt:
        case Op::scharr:
        case Op::box_filter:
        case Op::parabolic_envelope:
            if (cur == DType::u8) cur = DType::f64;
            break;
        case Op::iir_gaussian:
            if (input.rank() > 2 || cur == DType::boolean) return false;
            if (t.parameter > 0.0 && t.parameter < 0.5) return false;
            if (cur == DType::u8) cur = DType::f64;
            break;
        case Op::remap:
            if (input.rank() != 2 || cur == DType::boolean) return false;
            if (t.aux_order != 0 && t.aux_order != 1) return false;
            break;
        case Op::integral:
            cur = DType::f64;
            break;
        case Op::binary_pointwise:
            if (cur == DType::u8 || (cur == DType::f32 && t.aux_dtype == DType::f64)) cur = DType::f64;
            break;
        case Op::cast_f32: cur = DType::f32; break;
        case Op::cast_f64: cur = DType::f64; break;
        case Op::greater: cur = DType::boolean; break;
        default: break;
        }
        if (widest_pixel) *widest_pixel = std::max(*widest_pixel, size(pixel(cur)));
    }
    return true;
}

bool run_dag_ext_cuda(View input, GpuBranches paths, Outputs outputs, int* workers, GpuGroupStats* stats) {
    auto& gpu = *device();
    Context current(gpu.context);
    if (!gpu.ensure_dag_ext(current)) return false;

    // The input has its own allocation. Every transform produces a single
    // channel, and either reusable slot can hold any intermediate type.
    size_t widest_pixel = 0;
    std::vector<View> specs(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        if (!cuda_chain_supported(input, paths[i], specs[i], &widest_pixel)) return false;
    }

    Device::Lease lease(gpu, View{}, {}, true);
    if (!lease.slot || !lease.slot->ensure_stream()) return false;
    const auto stream = lease.slot->stream;

    const size_t pixels = input.height * input.width;
    const size_t in_bytes = bytes(input);
    const auto shape = input.shape();
    const size_t rank = input.rank();

    ScopedDeviceMem d_in, d_flag, d_a, d_b;
    const size_t slot_bytes = pixels * widest_pixel;
    if (!d_in.alloc(in_bytes) || !d_flag.alloc(sizeof(int)) ||
        !d_a.alloc(slot_bytes) || !d_b.alloc(slot_bytes)) return false;
    if (cuMemcpyHtoDAsync(d_in.ptr, input.data, in_bytes, stream) != CUDA_SUCCESS) return false;

    std::vector<std::vector<std::byte>> staged(paths.size());
    std::vector<int> nan_flags(paths.size(), 0);
    size_t total_out_bytes = 0;
    size_t total_launches = 0;

    ScopedDeviceMem d_scratch, d_v, d_z, d_aux, d_my, d_mx;
    std::vector<std::unique_ptr<ScopedDeviceMem>> weight_allocs;
    size_t cap_scratch = 0, cap_v = 0, cap_z = 0, cap_aux = 0, cap_my = 0, cap_mx = 0;

    auto ensure_mem = [&](ScopedDeviceMem& mem, size_t& cap, size_t req) -> bool {
        if (req <= cap) return true;
        if (!mem.alloc(req)) return false;
        cap = req;
        return true;
    };

    for (size_t bi = 0; bi < paths.size(); ++bi) {
        const auto ops = paths[bi];
        const size_t out_bytes = bytes(specs[bi]);
        staged[bi].resize(out_bytes);
        total_out_bytes += out_bytes;

        if (cuMemsetD32Async(d_flag.ptr, 0, 1, stream) != CUDA_SUCCESS) return false;

        CUdeviceptr d_cur = d_in.ptr;
        auto next_slot = [&]() -> CUdeviceptr { return (d_cur == d_a.ptr) ? d_b.ptr : d_a.ptr; };
        DType cur_dt = input.dtype;
        size_t cur_ch = input.channels;

        for (size_t idx = 0; idx < ops.size();) {
            const auto& t = ops[idx];
            if (t.op < Op::box_filter) {
                size_t seg_end = idx + 1;
                while (seg_end < ops.size() && ops[seg_end].op < Op::box_filter) ++seg_end;
                const auto seg = ops.subspan(idx, seg_end - idx);
                View seg_in = View::from_shape(nullptr, {shape.data(), rank}, cur_dt, cur_ch);
                std::vector<double> seg_weights;
                Plan seg_plan;
                if (!seg_plan.lower(seg_in, seg, Kind::resident, gpu.unified, &seg_weights)) return false;
                const size_t w_bytes = seg_weights.size() * sizeof(double);
                const size_t pad = w_bytes ? sizeof(double) : 0;
                CUdeviceptr d_weights_ptr = 0;
                if (w_bytes + pad > 0) {
                    auto wbuf = std::make_unique<ScopedDeviceMem>();
                    if (!wbuf->alloc(w_bytes + pad)) return false;
                    d_weights_ptr = wbuf->ptr;
                    weight_allocs.push_back(std::move(wbuf));
                    if (w_bytes && cuMemcpyHtoDAsync(d_weights_ptr + pad, seg_weights.data(), w_bytes, stream) != CUDA_SUCCESS)
                        return false;
                }
                const CUdeviceptr d_w = d_weights_ptr + pad;
                const CUdeviceptr d_inspect = pad ? d_weights_ptr : 0;
                CUdeviceptr unsafe_ptr = 0;
                for (size_t pi = 0; pi < seg_plan.passes.size(); ++pi) {
                    const auto& pass = seg_plan.passes[pi];
                    const auto& p = pass.params;
                    if (p.mode == Mode::gaussian && p.axis == 0) {
                        unsafe_ptr = pass.inspect ? d_inspect : 0;
                        if (unsafe_ptr && (cuMemsetD32Async(unsafe_ptr, 0, 1, stream) != CUDA_SUCCESS ||
                                           !launch(stream, gpu.inspect, (int(pixels) + block_width - 1) / block_width,
                                                   0, d_cur, int(pixels), unsafe_ptr)))
                            return false;
                    }
                    const CUdeviceptr dst = next_slot();
                    if (!launch(stream, pass.shared_bytes ? gpu.stencil : gpu.transform,
                                pass.blocks, pass.shared_bytes,
                                d_cur, dst, seg_plan.layout, p, d_w + pass.offset * sizeof(double),
                                unsafe_ptr, CUdeviceptr{0}))
                        return false;
                    d_cur = dst;
                    ++total_launches;
                }
                cur_dt = seg_plan.output;
                cur_ch = 1;
                idx = seg_end;
                continue;
            }

            if (t.op == Op::box_filter) {
                const int r = static_cast<int>(std::floor(t.parameter));
                const DType out_dt = (cur_dt == DType::u8) ? DType::f64 : cur_dt;
                if (r == 0) {
                    if (cur_dt == DType::u8) {
                        const CUdeviceptr dst = next_slot();
                        const int blocks = int((pixels + block_width - 1) / block_width);
                        if (!launch(stream, gpu.dag_cast_f64, blocks, 0,
                                    d_cur, dst, int(pixel(cur_dt)), int(pixels)))
                            return false;
                        d_cur = dst;
                        cur_dt = DType::f64;
                        ++total_launches;
                    }
                } else {
                    const int refl = (t.border == Border::reflect) ? 1 : 0;
                    for (size_t ax = 0; ax < rank; ++ax) {
                        size_t outer = 1, inner = 1;
                        for (size_t d = 0; d < ax; ++d) outer *= shape[d];
                        for (size_t d = ax + 1; d < rank; ++d) inner *= shape[d];
                        const size_t len = shape[ax];
                        const size_t work = (r <= 64) ? pixels : (outer * inner);
                        const int blocks = int((work + block_width - 1) / block_width);
                        const CUdeviceptr dst = next_slot();
                        if (!launch(stream, gpu.dag_box_axis, blocks, 0,
                                    d_cur, dst, int(pixel(cur_dt)), int(pixel(out_dt)),
                                    int(outer), int(len), int(inner), r, refl, d_flag.ptr))
                            return false;
                        d_cur = dst;
                        cur_dt = out_dt;
                        ++total_launches;
                    }
                }
                ++idx;
            } else if (t.op == Op::iir_gaussian) {
                if (cur_dt == DType::u8) {
                    const CUdeviceptr dst = next_slot();
                    const int blocks = int((pixels + block_width - 1) / block_width);
                    if (!launch(stream, gpu.dag_cast_f64, blocks, 0,
                                d_cur, dst, int(pixel(cur_dt)), int(pixels)))
                        return false;
                    d_cur = dst;
                    cur_dt = DType::f64;
                    ++total_launches;
                }
                if (t.parameter > 0.0) {
                    if (!ensure_mem(d_scratch, cap_scratch, pixels * 2 * sizeof(double))) return false;
                    BoxIirParams p{};
                    p.type = pixel(cur_dt);
                    p.h = int(input.height);
                    p.w = int(input.width);
                    p.mode = int(StripFilterMode::iir_yvv);
                    p.sigma = t.parameter;
                    const auto plan = make_yvv_host_plan(t.parameter);
                    p.a1 = plan.a1; p.a2 = plan.a2; p.a3 = plan.a3; p.B = plan.B;
                    std::memcpy(p.M, plan.M, sizeof(p.M));
                    if (input.width > 1 || input.height == 1) {
                        p.axis = 0;
                        const int blocks = int((input.height + block_width - 1) / block_width);
                        const CUdeviceptr dst = next_slot();
                        if (!launch(stream, gpu.box_iir_strip, blocks, 0, d_cur, dst, d_scratch.ptr, p))
                            return false;
                        d_cur = dst;
                        ++total_launches;
                    }
                    if (input.height > 1) {
                        p.axis = 1;
                        const int blocks = int((input.width + block_width - 1) / block_width);
                        const CUdeviceptr dst = next_slot();
                        if (!launch(stream, gpu.box_iir_strip, blocks, 0, d_cur, dst, d_scratch.ptr, p))
                            return false;
                        d_cur = dst;
                        ++total_launches;
                    }
                }
                ++idx;
            } else if (t.op == Op::remap) {
                const size_t map_bytes = pixels * size(pixel(t.aux_dtype));
                if (!ensure_mem(d_my, cap_my, map_bytes) || !ensure_mem(d_mx, cap_mx, map_bytes)) return false;
                if (cuMemcpyHtoDAsync(d_my.ptr, t.aux_a, map_bytes, stream) != CUDA_SUCCESS ||
                    cuMemcpyHtoDAsync(d_mx.ptr, t.aux_b, map_bytes, stream) != CUDA_SUCCESS)
                    return false;
                const RemapInterp interp = (t.aux_order == 0) ? RemapInterp::nearest : RemapInterp::bilinear;
                const RemapBorder border = (t.border == Border::reflect) ? RemapBorder::reflect : RemapBorder::nearest;
                const RemapParams p{pixel(cur_dt), pixel(t.aux_dtype), pixel(cur_dt),
                                    int(input.height), int(input.width), 1,
                                    int(input.height), int(input.width), int(interp), int(border), t.aux_cval};
                const int blocks = int((pixels + block_width - 1) / block_width);
                const CUdeviceptr dst = next_slot();
                if (!launch(stream, gpu.remap_2d, blocks, 0, d_cur, d_my.ptr, d_mx.ptr, dst, p))
                    return false;
                d_cur = dst;
                ++total_launches;
                ++idx;
            } else if (t.op == Op::parabolic_envelope) {
                if (cur_dt == DType::u8) {
                    const CUdeviceptr dst = next_slot();
                    const int blocks = int((pixels + block_width - 1) / block_width);
                    if (!launch(stream, gpu.dag_cast_f64, blocks, 0,
                                d_cur, dst, int(pixel(cur_dt)), int(pixels)))
                        return false;
                    d_cur = dst;
                    cur_dt = DType::f64;
                    ++total_launches;
                }
                size_t max_lines = 1, max_z = 0;
                for (size_t ax = 0; ax < rank; ++ax) {
                    const size_t nl = pixels / shape[ax];
                    max_lines = std::max(max_lines, nl);
                    max_z = std::max(max_z, nl * (shape[ax] + 1));
                }
                if (!ensure_mem(d_v, cap_v, pixels * sizeof(long long)) ||
                    !ensure_mem(d_z, cap_z, max_z * sizeof(double)))
                    return false;
                const int lower = (t.aux_order != 0) ? 1 : 0;
                const Pixel pt = pixel(cur_dt);
                for (size_t ax = rank; ax-- > 0;) {
                    size_t outer = 1, inner = 1;
                    for (size_t d = 0; d < ax; ++d) outer *= shape[d];
                    for (size_t d = ax + 1; d < rank; ++d) inner *= shape[d];
                    const size_t len = shape[ax];
                    const int blocks = int((outer * inner + block_width - 1) / block_width);
                    const CUdeviceptr dst = next_slot();
                    if (!launch(stream, gpu.parabolic_line, blocks, 0,
                                d_cur, dst, pt, int(outer), int(len), int(inner),
                                t.parameter, lower, d_v.ptr, d_z.ptr))
                        return false;
                    d_cur = dst;
                    ++total_launches;
                }
                ++idx;
            } else if (t.op == Op::integral) {
                for (size_t ax = 0; ax < rank; ++ax) {
                    size_t outer = 1, inner = 1;
                    for (size_t d = 0; d < ax; ++d) outer *= shape[d];
                    for (size_t d = ax + 1; d < rank; ++d) inner *= shape[d];
                    const size_t len = shape[ax];
                    const int blocks = int((outer * inner + block_width - 1) / block_width);
                    const CUdeviceptr dst = next_slot();
                    if (!launch(stream, gpu.dag_integral_axis, blocks, 0,
                                d_cur, dst, int(pixel(cur_dt)), int(outer), int(len), int(inner), d_flag.ptr))
                        return false;
                    d_cur = dst;
                    cur_dt = DType::f64;
                    ++total_launches;
                }
                ++idx;
            } else if (t.op == Op::binary_pointwise) {
                const size_t abytes = pixels * size(pixel(t.aux_dtype));
                if (!ensure_mem(d_aux, cap_aux, abytes)) return false;
                if (cuMemcpyHtoDAsync(d_aux.ptr, t.aux_a, abytes, stream) != CUDA_SUCCESS) return false;
                const DType out_dt = (cur_dt == DType::u8 || t.aux_dtype == DType::f64) ? DType::f64 : cur_dt;
                const int blocks = int((pixels + block_width - 1) / block_width);
                const CUdeviceptr dst = next_slot();
                if (!launch(stream, gpu.dag_binary_pointwise, blocks, 0,
                            d_cur, d_aux.ptr, dst, int(pixel(cur_dt)), int(pixel(t.aux_dtype)),
                            int(pixel(out_dt)), int(t.binary_op), int(pixels), d_flag.ptr))
                    return false;
                d_cur = dst;
                cur_dt = out_dt;
                ++total_launches;
                ++idx;
            }
        }

        if (cur_dt == DType::f32 || cur_dt == DType::f64) {
            const int blocks = int((pixels + block_width - 1) / block_width);
            if (!launch(stream, gpu.dag_check_nan, blocks, 0, d_cur, int(pixel(cur_dt)), int(pixels), d_flag.ptr))
                return false;
        }
        if (cuMemcpyDtoHAsync(&nan_flags[bi], d_flag.ptr, sizeof(int), stream) != CUDA_SUCCESS ||
            cuMemcpyDtoHAsync(staged[bi].data(), d_cur, out_bytes, stream) != CUDA_SUCCESS)
            return false;
    }

    if (cuStreamSynchronize(stream) != CUDA_SUCCESS) return false;
    for (int f : nan_flags) {
        if (f != 0) return false;
    }
    for (size_t bi = 0; bi < paths.size(); ++bi) {
        if (!staged[bi].empty()) std::memcpy(outputs[bi], staged[bi].data(), staged[bi].size());
    }
    if (workers) *workers = 1;
    if (stats) *stats = {in_bytes + total_out_bytes, in_bytes + total_out_bytes, 0, total_launches};
    return true;
}
} // namespace

bool gpu_available() {
    if (requested_gpu_backend() == RequestedBackend::vulkan) return vulkan_available();
    return device()->available();
}
std::string gpu_name() {
    if (requested_gpu_backend() == RequestedBackend::vulkan) return vulkan_name();
    return device()->available() ? device()->name : "";
}

bool gpu_supports(View input, std::span<const Transform> ops) {
    if (requested_gpu_backend() == RequestedBackend::vulkan) return vulkan_supports(input, ops);
    View result;
    return cuda_chain_supported(input, ops, result) && device()->available();
}

cost::DeviceCost gpu_cost(View input, GpuBranches paths) {
    if (requested_gpu_backend() == RequestedBackend::vulkan) return {};
    if (!addressable(input)) return {};
    ir::Environment env;
    if (!env.held) return {};
    const bool any_cycle4 = std::any_of(paths.begin(), paths.end(), [](Ops ops) { return has_cycle4_op(ops); });
    if (any_cycle4) {
        cost::DeviceTraffic traffic{bytes(input)};
        size_t launches = 0;
        double operations = 0;
        for (const auto ops : paths) {
            View out_spec;
            if (!cuda_chain_supported(input, ops, out_spec)) return {};
            for (const auto& t : ops) {
                switch (t.op) {
                case Op::gaussian:
                    operations += describe(t).ops_per_pixel * 0.5 * input.rank();
                    launches += input.rank();
                    break;
                case Op::sobel:
                case Op::prewitt:
                case Op::scharr:
                    if (input.rank() == 1) operations += input.dtype == DType::u8 ? 3 : 1;
                    else if (input.rank() == 2) operations += describe(t).ops_per_pixel;
                    else operations += 2.0 * input.rank() * slimcv::detail::gradient_nd_taps(input.rank());
                    ++launches;
                    break;
                case Op::box_filter:
                    operations += 4.0 * input.rank();
                    launches += input.rank();
                    break;
                case Op::iir_gaussian:
                    operations += 28.0 * 0.5 * input.rank();
                    launches += input.rank();
                    break;
                case Op::remap:
                    operations += 22.0;
                    traffic.upload += input.height * input.width * size(pixel(t.aux_dtype)) * 2;
                    ++launches;
                    break;
                case Op::parabolic_envelope:
                    operations += 20.0 * 0.5 * input.rank();
                    launches += input.rank();
                    break;
                case Op::integral:
                    operations += 2.0 * input.rank();
                    launches += input.rank();
                    break;
                case Op::binary_pointwise:
                    operations += 2.0;
                    traffic.upload += input.height * input.width * size(pixel(t.aux_dtype));
                    ++launches;
                    break;
                default:
                    operations += describe(t).ops_per_pixel;
                    ++launches;
                    break;
                }
            }
            const size_t ob = bytes(out_spec);
            const bool flt = (out_spec.dtype == DType::f32 || out_spec.dtype == DType::f64);
            if (!traffic.add(out_spec.dtype, ob, ob + (flt ? sizeof(int) : 0))) return {};
        }
        return cost::device_cost(input.dtype, traffic, operations * input.height * input.width, std::max<size_t>(1, launches));
    }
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
    if (std::any_of(paths.begin(), paths.end(), [](Ops ops) { return has_cycle4_op(ops); })) {
        return run_dag_ext_cuda(input, paths, outputs, workers, stats);
    }
    auto& gpu = *device();
    Context current(gpu.context);
    if (!gpu.initialize(current)) return false;
    Device::Lease lease(gpu, input, paths, false);
    return lease.slot && gpu.run(*lease.slot, input, paths, outputs, workers, nullptr, nullptr, stats) == Status::success;
}

bool gpu_run_group(View input, GpuBranches paths, Outputs outputs, int& workers, GpuGroupStats& stats) {
    if (requested_gpu_backend() == RequestedBackend::vulkan)
        return vulkan_run_group(input, paths, outputs, workers, stats);
    if (!addressable(input) || !supported_fp() || paths.empty() || outputs.size() != paths.size()) return false;
    for (size_t i = 0; i < paths.size(); ++i) {
        View res;
        if (!cuda_chain_supported(input, paths[i], res) || !disjoint(input, paths[i], res, outputs[i], nullptr))
            return false;
    }
    return run_host(input, paths, outputs, &workers, &stats);
}

bool gpu_run(View input, std::span<const Transform> ops, void* output, int* workers) {
    if (requested_gpu_backend() == RequestedBackend::vulkan) {
        if (!vulkan_run(input, ops, output)) return false;
        if (workers) *workers = 1;
        return true;
    }
    View result;
    return cuda_chain_supported(input, ops, result) && disjoint(input, ops, result, output, workers) &&
           run_host(input, {&ops, 1}, {&output, 1}, workers);
}

bool cuda_remap_2d(
    const void* src, const void* map_y, const void* map_x, void* dst,
    DType src_dtype, DType map_dtype, DType dst_dtype,
    std::size_t src_h, std::size_t src_w, std::size_t channels,
    std::size_t dst_h, std::size_t dst_w,
    RemapInterp interp, RemapBorder border, double cval) {
    if (!src || !map_y || !map_x || !dst || !src_h || !src_w || !channels || !dst_h || !dst_w) return false;
    if (src_dtype == DType::boolean || dst_dtype == DType::boolean) return false;
    if (map_dtype != DType::f32 && map_dtype != DType::f64) return false;
    if (!supported_fp()) return false;
    constexpr size_t int_lim = static_cast<size_t>(std::numeric_limits<int>::max());
    size_t src_px = 0, src_elems = 0, dst_px = 0, dst_elems = 0;
    size_t src_bytes = 0, map_bytes = 0, dst_bytes = 0;
    const Pixel sp = pixel(src_dtype), mp = pixel(map_dtype), dp = pixel(dst_dtype);
    if (!slimcv::detail::try_multiply(src_h, src_w, int_lim, src_px) ||
        !slimcv::detail::try_multiply(src_px, channels, int_lim, src_elems) ||
        !slimcv::detail::try_multiply(src_elems, size(sp), std::numeric_limits<size_t>::max(), src_bytes) ||
        !slimcv::detail::try_multiply(dst_h, dst_w, int_lim, dst_px) ||
        !slimcv::detail::try_multiply(dst_px, channels, int_lim, dst_elems) ||
        !slimcv::detail::try_multiply(dst_elems, size(dp), std::numeric_limits<size_t>::max(), dst_bytes) ||
        !slimcv::detail::try_multiply(dst_px, size(mp), std::numeric_limits<size_t>::max(), map_bytes))
        return false;

    auto& gpu = *device();
    Context current(gpu.context);
    if (!gpu.initialize(current)) return false;
    Device::Lease lease(gpu, View{}, {}, true);
    if (!lease.slot || !lease.slot->ensure_stream()) return false;
    const auto stream = lease.slot->stream;

    ScopedDeviceMem d_src, d_my, d_mx, d_dst;
    if (!d_src.alloc(src_bytes) || !d_my.alloc(map_bytes) || !d_mx.alloc(map_bytes) || !d_dst.alloc(dst_bytes))
        return false;
    if (cuMemcpyHtoDAsync(d_src.ptr, src, src_bytes, stream) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(d_my.ptr, map_y, map_bytes, stream) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(d_mx.ptr, map_x, map_bytes, stream) != CUDA_SUCCESS)
        return false;
    const RemapParams p{sp, mp, dp, int(src_h), int(src_w), int(channels),
                        int(dst_h), int(dst_w), int(interp), int(border), cval};
    const int blocks = int((dst_px + block_width - 1) / block_width);
    if (!launch(stream, gpu.remap_2d, blocks, 0, d_src.ptr, d_my.ptr, d_mx.ptr, d_dst.ptr, p)) {
        cuStreamSynchronize(stream);
        return false;
    }
    if (cuMemcpyDtoHAsync(dst, d_dst.ptr, dst_bytes, stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS)
        return false;
    return true;
}

bool cuda_box_iir_strip(
    const void* src, void* dst,
    DType dtype,
    std::size_t height, std::size_t width,
    StripFilterMode mode,
    int radius,
    double sigma) {
    if (!src || !dst || !height || !width) return false;
    if (dtype != DType::f32 && dtype != DType::f64) return false;
    if (mode == StripFilterMode::iir_yvv && (!(sigma > 0.0) || !std::isfinite(sigma))) return false;
    if (!supported_fp()) return false;
    constexpr size_t int_lim = static_cast<size_t>(std::numeric_limits<int>::max());
    size_t n_elem = 0, elem_bytes = 0;
    const Pixel pt = pixel(dtype);
    if (!slimcv::detail::try_multiply(height, width, int_lim, n_elem) ||
        !slimcv::detail::try_multiply(n_elem, size(pt), std::numeric_limits<size_t>::max(), elem_bytes))
        return false;

    auto& gpu = *device();
    Context current(gpu.context);
    if (!gpu.initialize(current)) return false;
    Device::Lease lease(gpu, View{}, {}, true);
    if (!lease.slot || !lease.slot->ensure_stream()) return false;
    const auto stream = lease.slot->stream;

    ScopedDeviceMem d_src, d_tmp, d_dst, d_scratch;
    if (!d_src.alloc(elem_bytes) || !d_tmp.alloc(elem_bytes) || !d_dst.alloc(elem_bytes)) return false;
    if (mode == StripFilterMode::iir_yvv) {
        size_t sc_bytes = 0;
        if (!slimcv::detail::try_multiply(n_elem, 2 * sizeof(double), std::numeric_limits<size_t>::max(), sc_bytes) ||
            !d_scratch.alloc(sc_bytes))
            return false;
    }
    if (cuMemcpyHtoDAsync(d_src.ptr, src, elem_bytes, stream) != CUDA_SUCCESS) return false;

    BoxIirParams p{};
    p.type = pt;
    p.h = int(height);
    p.w = int(width);
    p.mode = int(mode);
    p.radius = radius;
    p.sigma = sigma;
    if (mode == StripFilterMode::iir_yvv) {
        const auto plan = make_yvv_host_plan(sigma);
        p.a1 = plan.a1; p.a2 = plan.a2; p.a3 = plan.a3; p.B = plan.B;
        std::memcpy(p.M, plan.M, sizeof(p.M));
    }

    auto blocks_for = [&](int axis) {
        if (mode == StripFilterMode::box && radius <= 64)
            return int((n_elem + block_width - 1) / block_width);
        const size_t n_lines = axis == 0 ? height : width;
        return int((n_lines + block_width - 1) / block_width);
    };
    p.axis = 0;
    if (!launch(stream, gpu.box_iir_strip, blocks_for(0), 0, d_src.ptr, d_tmp.ptr, d_scratch.ptr, p)) {
        cuStreamSynchronize(stream);
        return false;
    }
    p.axis = 1;
    if (!launch(stream, gpu.box_iir_strip, blocks_for(1), 0, d_tmp.ptr, d_dst.ptr, d_scratch.ptr, p)) {
        cuStreamSynchronize(stream);
        return false;
    }
    if (cuMemcpyDtoHAsync(dst, d_dst.ptr, elem_bytes, stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS)
        return false;
    return true;
}

bool cuda_parabolic_line(
    const void* src, void* dst,
    DType dtype,
    std::size_t outer, std::size_t line_len, std::size_t inner,
    double scale, bool lower_envelope) {
    if (!src || !dst || !outer || !line_len || !inner || !(scale >= 0.0) || !std::isfinite(scale)) return false;
    if (dtype != DType::f32 && dtype != DType::f64) return false;
    if (!supported_fp()) return false;
    constexpr size_t int_lim = static_cast<size_t>(std::numeric_limits<int>::max());
    size_t num_lines = 0, total_elems = 0, elem_bytes = 0, v_bytes = 0, z_bytes = 0;
    const Pixel pt = pixel(dtype);
    if (!slimcv::detail::try_multiply(outer, inner, int_lim, num_lines) ||
        !slimcv::detail::try_multiply(num_lines, line_len, int_lim, total_elems) ||
        !slimcv::detail::try_multiply(total_elems, size(pt), std::numeric_limits<size_t>::max(), elem_bytes) ||
        !slimcv::detail::try_multiply(total_elems, sizeof(long long), std::numeric_limits<size_t>::max(), v_bytes) ||
        !slimcv::detail::try_multiply(num_lines * (line_len + 1), sizeof(double), std::numeric_limits<size_t>::max(), z_bytes))
        return false;
    if (line_len > int_lim) return false;

    auto& gpu = *device();
    Context current(gpu.context);
    if (!gpu.initialize(current)) return false;
    Device::Lease lease(gpu, View{}, {}, true);
    if (!lease.slot || !lease.slot->ensure_stream()) return false;
    const auto stream = lease.slot->stream;

    ScopedDeviceMem d_src, d_dst, d_v, d_z;
    if (!d_src.alloc(elem_bytes) || !d_dst.alloc(elem_bytes) || !d_v.alloc(v_bytes) || !d_z.alloc(z_bytes))
        return false;
    if (cuMemcpyHtoDAsync(d_src.ptr, src, elem_bytes, stream) != CUDA_SUCCESS) return false;
    const int blocks = int((num_lines + block_width - 1) / block_width);
    if (!launch(stream, gpu.parabolic_line, blocks, 0, d_src.ptr, d_dst.ptr, pt,
                int(outer), int(line_len), int(inner), scale, int(lower_envelope), d_v.ptr, d_z.ptr)) {
        cuStreamSynchronize(stream);
        return false;
    }
    if (cuMemcpyDtoHAsync(dst, d_dst.ptr, elem_bytes, stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS)
        return false;
    return true;
}

bool cuda_sgm_pass(
    const std::uint16_t* cost, std::uint32_t* agg,
    std::size_t height, std::size_t width, std::size_t disp_count,
    int dx, int dy,
    std::uint16_t p1, std::uint16_t p2) {
    if (!cost || !agg || !height || !width || !disp_count || disp_count > 8000) return false;
    if (dx < -1 || dx > 1 || dy < -1 || dy > 1 || (dx == 0 && dy == 0)) return false;
    constexpr size_t int_lim = static_cast<size_t>(std::numeric_limits<int>::max());
    size_t pixels = 0, total = 0, cost_bytes = 0, agg_bytes = 0;
    if (!slimcv::detail::try_multiply(height, width, int_lim, pixels) ||
        !slimcv::detail::try_multiply(pixels, disp_count, int_lim, total) ||
        !slimcv::detail::try_multiply(total, sizeof(std::uint16_t), std::numeric_limits<size_t>::max(), cost_bytes) ||
        !slimcv::detail::try_multiply(total, sizeof(std::uint32_t), std::numeric_limits<size_t>::max(), agg_bytes))
        return false;

    auto& gpu = *device();
    Context current(gpu.context);
    if (!gpu.initialize(current)) return false;
    Device::Lease lease(gpu, View{}, {}, true);
    if (!lease.slot || !lease.slot->ensure_stream()) return false;
    const auto stream = lease.slot->stream;

    ScopedDeviceMem d_cost, d_agg;
    if (!d_cost.alloc(cost_bytes) || !d_agg.alloc(agg_bytes)) return false;
    if (cuMemcpyHtoDAsync(d_cost.ptr, cost, cost_bytes, stream) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(d_agg.ptr, agg, agg_bytes, stream) != CUDA_SUCCESS)
        return false;

    const int num_lines = dy == 0 ? int(height) : dx == 0 ? int(width) : int(width + height - 1);
    const unsigned shared_bytes = static_cast<unsigned>((2 * disp_count + block_width) * sizeof(std::uint16_t));
    if (!launch(stream, gpu.sgm_pass, num_lines, shared_bytes,
                d_cost.ptr, d_agg.ptr, int(height), int(width), int(disp_count), dx, dy, p1, p2)) {
        cuStreamSynchronize(stream);
        return false;
    }
    if (cuMemcpyDtoHAsync(agg, d_agg.ptr, agg_bytes, stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS)
        return false;
    return true;
}

bool cuda_tiled_knn_l2_popcnt(
    const void* queries, std::size_t n_queries,
    const void* database, std::size_t n_db,
    std::size_t dim, std::size_t k,
    KnnMetric metric,
    std::int64_t* out_indices,
    double* out_distances) {
    if (!k || k > 64) return false;
    if (!n_queries) return true;
    if (!queries || !out_indices || !out_distances) return false;
    if (!n_db) {
        const double inf = std::numeric_limits<double>::infinity();
        std::fill_n(out_indices, n_queries * k, std::int64_t(-1));
        std::fill_n(out_distances, n_queries * k, inf);
        return true;
    }
    if (!database || !dim || !supported_fp()) return false;
    constexpr size_t int_lim = static_cast<size_t>(std::numeric_limits<int>::max());
    if (n_queries > int_lim || n_db > int_lim || dim > int_lim) return false;
    const size_t elem_sz = metric == KnnMetric::hamming ? sizeof(std::uint8_t) : sizeof(float);
    size_t q_bytes = 0, db_bytes = 0, idx_bytes = 0, dist_bytes = 0;
    if (!slimcv::detail::try_multiply(n_queries, dim * elem_sz, std::numeric_limits<size_t>::max(), q_bytes) ||
        !slimcv::detail::try_multiply(n_db, dim * elem_sz, std::numeric_limits<size_t>::max(), db_bytes) ||
        !slimcv::detail::try_multiply(n_queries * k, sizeof(std::int64_t), std::numeric_limits<size_t>::max(), idx_bytes) ||
        !slimcv::detail::try_multiply(n_queries * k, sizeof(double), std::numeric_limits<size_t>::max(), dist_bytes))
        return false;

    auto& gpu = *device();
    Context current(gpu.context);
    if (!gpu.initialize(current)) return false;
    Device::Lease lease(gpu, View{}, {}, true);
    if (!lease.slot || !lease.slot->ensure_stream()) return false;
    const auto stream = lease.slot->stream;

    ScopedDeviceMem d_q, d_db, d_idx, d_dist;
    if (!d_q.alloc(q_bytes) || !d_db.alloc(db_bytes) || !d_idx.alloc(idx_bytes) || !d_dist.alloc(dist_bytes))
        return false;
    if (cuMemcpyHtoDAsync(d_q.ptr, queries, q_bytes, stream) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(d_db.ptr, database, db_bytes, stream) != CUDA_SUCCESS)
        return false;

    const unsigned blocks = static_cast<unsigned>((n_queries + 15) / 16);
    int arg_nq = int(n_queries), arg_ndb = int(n_db), arg_dim = int(dim), arg_k = int(k), arg_m = int(metric);
    void* params[] = {&d_q.ptr, &arg_nq, &d_db.ptr, &arg_ndb, &arg_dim, &arg_k, &arg_m, &d_idx.ptr, &d_dist.ptr};
    if (cuLaunchKernel(gpu.tiled_knn_l2_popcnt, blocks, 1, 1, 16, 16, 1, 0, stream, params, nullptr) != CUDA_SUCCESS) {
        cuStreamSynchronize(stream);
        return false;
    }
    if (cuMemcpyDtoHAsync(out_indices, d_idx.ptr, idx_bytes, stream) != CUDA_SUCCESS ||
        cuMemcpyDtoHAsync(out_distances, d_dist.ptr, dist_bytes, stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS)
        return false;
    return true;
}

bool cuda_gmg_rb_smooth(
    void* u_fine, const void* rhs_fine,
    DType dtype,
    std::size_t h, std::size_t w,
    double alpha, double inv_h2,
    double inv_h2_end_r, double inv_h2_end_c,
    bool dirichlet_bc, int sweeps,
    const void* u_coarse, std::size_t hc, std::size_t wc) {
    if (!u_fine || !rhs_fine || !h || !w || sweeps < 0) return false;
    if (dtype != DType::f32 && dtype != DType::f64) return false;
    if (u_coarse && (!hc || !wc)) return false;
    if (!supported_fp()) return false;
    constexpr size_t int_lim = static_cast<size_t>(std::numeric_limits<int>::max());
    const Pixel pt = pixel(dtype);
    size_t n_fine = 0, fine_bytes = 0, coarse_bytes = 0;
    if (!slimcv::detail::try_multiply(h, w, int_lim, n_fine) ||
        !slimcv::detail::try_multiply(n_fine, size(pt), std::numeric_limits<size_t>::max(), fine_bytes))
        return false;
    if (u_coarse) {
        size_t n_coarse = 0;
        if (!slimcv::detail::try_multiply(hc, wc, int_lim, n_coarse) ||
            !slimcv::detail::try_multiply(n_coarse, size(pt), std::numeric_limits<size_t>::max(), coarse_bytes))
            return false;
    }

    auto& gpu = *device();
    Context current(gpu.context);
    if (!gpu.initialize(current)) return false;
    Device::Lease lease(gpu, View{}, {}, true);
    if (!lease.slot || !lease.slot->ensure_stream()) return false;
    const auto stream = lease.slot->stream;

    ScopedDeviceMem d_u, d_rhs, d_coarse;
    if (!d_u.alloc(fine_bytes) || !d_rhs.alloc(fine_bytes)) return false;
    if (u_coarse && !d_coarse.alloc(coarse_bytes)) return false;
    if (cuMemcpyHtoDAsync(d_u.ptr, u_fine, fine_bytes, stream) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(d_rhs.ptr, rhs_fine, fine_bytes, stream) != CUDA_SUCCESS)
        return false;
    if (u_coarse && cuMemcpyHtoDAsync(d_coarse.ptr, u_coarse, coarse_bytes, stream) != CUDA_SUCCESS)
        return false;

    const int blocks = int((n_fine + block_width - 1) / block_width);
    const int ih = int(h), iw = int(w), ihc = int(hc), iwc = int(wc), dbc = int(dirichlet_bc);
    if (u_coarse) {
        if (!launch(stream, gpu.gmg_rb_smooth, blocks, 0, d_u.ptr, d_rhs.ptr, d_coarse.ptr, pt,
                    ih, iw, ihc, iwc, alpha, inv_h2, inv_h2_end_r, inv_h2_end_c, dbc, -1)) {
            cuStreamSynchronize(stream);
            return false;
        }
    }
    for (int s = 0; s < sweeps; ++s) {
        for (int color = 0; color < 2; ++color) {
            if (!launch(stream, gpu.gmg_rb_smooth, blocks, 0, d_u.ptr, d_rhs.ptr, d_coarse.ptr, pt,
                        ih, iw, ihc, iwc, alpha, inv_h2, inv_h2_end_r, inv_h2_end_c, dbc, color)) {
                cuStreamSynchronize(stream);
                return false;
            }
        }
    }
    if (cuMemcpyDtoHAsync(u_fine, d_u.ptr, fine_bytes, stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS)
        return false;
    return true;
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
bool gpu_available() {
    if (requested_gpu_backend() == RequestedBackend::vulkan) return vulkan_available();
    return false;
}
std::string gpu_name() {
    if (requested_gpu_backend() == RequestedBackend::vulkan) return vulkan_name();
    return {};
}
bool gpu_supports(View input, std::span<const Transform> ops) {
    if (requested_gpu_backend() == RequestedBackend::vulkan) return vulkan_supports(input, ops);
    return false;
}
bool gpu_run(View input, std::span<const Transform> ops, void* output, int* workers) {
    if (requested_gpu_backend() == RequestedBackend::vulkan) {
        if (!vulkan_run(input, ops, output)) return false;
        if (workers) *workers = 1;
        return true;
    }
    return false;
}
cost::DeviceCost gpu_cost(View, GpuBranches) { return {}; }
bool gpu_run_group(View input, GpuBranches paths, std::span<void* const> outputs, int& workers, GpuGroupStats& stats) {
    if (requested_gpu_backend() == RequestedBackend::vulkan)
        return vulkan_run_group(input, paths, outputs, workers, stats);
    return false;
}

bool cuda_remap_2d(const void*, const void*, const void*, void*, DType, DType, DType,
                   std::size_t, std::size_t, std::size_t, std::size_t, std::size_t,
                   RemapInterp, RemapBorder, double) { return false; }
bool cuda_box_iir_strip(const void*, void*, DType, std::size_t, std::size_t,
                        StripFilterMode, int, double) { return false; }
bool cuda_parabolic_line(const void*, void*, DType, std::size_t, std::size_t, std::size_t,
                         double, bool) { return false; }
bool cuda_sgm_pass(const std::uint16_t*, std::uint32_t*, std::size_t, std::size_t, std::size_t,
                   int, int, std::uint16_t, std::uint16_t) { return false; }
bool cuda_tiled_knn_l2_popcnt(const void*, std::size_t, const void*, std::size_t,
                              std::size_t, std::size_t, KnnMetric, std::int64_t*, double*) { return false; }
bool cuda_gmg_rb_smooth(void*, const void*, DType, std::size_t, std::size_t,
                        double, double, double, double, bool, int,
                        const void*, std::size_t, std::size_t) { return false; }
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

namespace slimcv::pipeline::backend {
RequestedBackend requested_gpu_backend() noexcept {
#ifdef _MSC_VER
    char value[32];
    std::size_t length = 0;
    if (getenv_s(&length, value, sizeof(value), "SLIMCV_PIPELINE_BACKEND") != 0 || length <= 1)
        return RequestedBackend::automatic;
#else
    const char* value = std::getenv("SLIMCV_PIPELINE_BACKEND");
    if (!value || !*value) return RequestedBackend::automatic;
#endif
    if (std::strcmp(value, "cpu") == 0) return RequestedBackend::cpu;
    if (std::strcmp(value, "cuda") == 0) return RequestedBackend::cuda;
    if (std::strcmp(value, "vulkan") == 0) return RequestedBackend::vulkan;
    return RequestedBackend::automatic;
}

BackendKind active_gpu_backend() {
    switch (requested_gpu_backend()) {
    case RequestedBackend::cpu: return BackendKind::cpu;
    case RequestedBackend::vulkan: return vulkan_available() ? BackendKind::vulkan : BackendKind::cpu;
    case RequestedBackend::cuda:
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        return device()->available() ? BackendKind::cuda : BackendKind::cpu;
#else
        return BackendKind::cpu;
#endif
    case RequestedBackend::automatic:
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        return device()->available() ? BackendKind::cuda : BackendKind::cpu;
#else
        return BackendKind::cpu;
#endif
    }
    return BackendKind::cpu;
}
} // namespace slimcv::pipeline::backend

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
