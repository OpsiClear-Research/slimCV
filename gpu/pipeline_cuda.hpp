#pragma once

#include <nvrtc.h>
#include <iterator>
#include <memory>
#include <string>

namespace slimcv::pipeline::backend::cuda {

// One ABI for the C++ driver and the NVRTC program. A stencil splits its
// inline expression at prefix: steps before the stencil, then after it.
#define SLIMCV_KERNEL_ABI \
    constexpr int block_width = 256, paired_radius = 16; \
    constexpr int tile_width = 32, tile_height = block_width/tile_width; \
    enum class Pixel : int { u8, f32, f64, boolean }; \
    enum class Mode : int { point, gray, gradient, gaussian }; \
    enum class Code : int { invert, greater, scale, add, clamp, cast, normalize }; \
    struct Layout { int pixels, rank, extent[4], stride[4]; }; \
    struct PlaneMap { int pixels, width, height, source_plane, origin, row, col, channels, bytes; }; \
    struct Step { double parameter; Code code; Pixel output; }; \
    struct Params { \
        Mode mode; Pixel input, intermediate; int axis, avx, radius, reflect, pair_axes, fast; \
        Pixel source; int rgb, prefix; \
        double smooth[4]; int count, pack; Step steps[16]; \
    };
SLIMCV_KERNEL_ABI
#define SLIMCV_STRINGIFY_IMPL(...) #__VA_ARGS__
#define SLIMCV_STRINGIFY(...) SLIMCV_STRINGIFY_IMPL(__VA_ARGS__)
constexpr char kernels[] = SLIMCV_STRINGIFY(SLIMCV_KERNEL_ABI) R"CUDA(

// The host folds both crop and orientation into a signed source stride
// per destination axis. Copy words, not arithmetic values: even signaling
// NaNs and noncanonical boolean bytes are unchanged by a permutation.
template<class Word>
__device__ void copy_pixel(const void* src, void* dst, int from, int to, int channels) {
    const auto* in = static_cast<const Word*>(src);
    auto* out = static_cast<Word*>(dst);
    for (int c = 0; c < channels; ++c) out[to*channels+c] = in[from*channels+c];
}

extern "C" __global__ void reindex(const void* src, void* dst, PlaneMap map) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= map.pixels) return;
    const int y = i/map.width;
    const int j = (y/map.height)*map.source_plane + map.origin
                + (y%map.height)*map.row + (i%map.width)*map.col;
    if (map.bytes == 8) copy_pixel<unsigned long long>(src, dst, j, i, map.channels);
    else if (map.bytes == 4) copy_pixel<unsigned>(src, dst, j, i, map.channels);
    else copy_pixel<unsigned char>(src, dst, j, i, map.channels);
}

__device__ double load(const void* src, Pixel type, int i) {
    if (type == Pixel::f32) return static_cast<const float*>(src)[i];
    if (type == Pixel::f64) return static_cast<const double*>(src)[i];
    unsigned char x = static_cast<const unsigned char*>(src)[i];
    return type == Pixel::boolean ? int(x != 0) : int(x);
}

template<class T>
__device__ T gray(const void* src, Pixel type, int i) {
    const double scale = type == Pixel::u8 ? 1.0/255.0 : 1.0;
    return T(load(src, type, 3*i)) * T(0.2125*scale)
         + T(load(src, type, 3*i+1)) * T(0.7154*scale)
         + T(load(src, type, 3*i+2)) * T(0.0721*scale);
}

__device__ double point(const void* src, Pixel type, int i, bool rgb) {
    if (!rgb) return load(src, type, i);
    return type == Pixel::f32 ? gray<float>(src, type, i) : gray<double>(src, type, i);
}

__device__ float root(float x) { return __fsqrt_rn(x); }
__device__ double root(double x) { return __dsqrt_rn(x); }

template<class T>
__device__ T gradient_2d(const void* src, const Layout& s, const Params& p, int i,
                        const double* tile = nullptr, int pitch = 0) {
    const int w = s.extent[1], x = i % w, stride = tile ? pitch : w;
    const int l = x ? -1 : 0, r = x+1 < w ? 1 : 0;
    const int top = i >= w ? -stride : 0, bottom = i < s.pixels-w ? stride : 0;
    // The SDK's AVX2 uint8 interior normalizes the magnitude; its border,
    // four-lane tail and scalar implementation normalize individual samples.
    const bool packed = p.input == Pixel::u8 && p.avx && x && x <= (w-2)/4*4;
    const double divisor = p.input == Pixel::u8 && !packed ? 255.0 : 1.0;
    const auto sample = [&](int j) { return T((tile ? tile[j] : load(src, p.input, i+j))/divisor); };
    const T tl = sample(l+top), tr = sample(r+top);
    const T bl = sample(l+bottom), br = sample(r+bottom);
    const T a = T(p.smooth[0]), b = T(p.smooth[1]);
    const T dx = (tr-tl)*a + (sample(r)-sample(l))*b + (br-bl)*a;
    const T dy = (bl-tl)*a + (sample(bottom)-sample(top))*b + (br-tr)*a;
    return root(dx*dx+dy*dy) / T(1.4142135623730951 * (packed ? 255.0 : 1.0));
}

__device__ double sample_nd(const void* src, Pixel type, int i) {
    const double value = load(src, type, i);
    return type == Pixel::u8 ? value*(1.0/255.0) : value;
}

template<class T, int Rank>
__device__ T magnitude(const double (&component)[Rank]) {
    T sum = 0;
    #pragma unroll
    for (int d = 0; d < Rank; ++d) {
        const T c = T(component[d]);
        sum += c*c;
    }
    return root(sum)/T(root(double(Rank)));
}

template<int Rank>
__device__ double gradient_nd(const void* src, const Layout& s, const Params& p, int i) {
    int left[Rank], right[Rank], taps = 1;
    #pragma unroll
    for (int d = 0; d < Rank; ++d) {
        const int stride = s.stride[d], n = s.extent[d], pos = (i/stride)%n;
        left[d] = pos ? -stride : 0;
        right[d] = pos+1 < n ? stride : 0;
        taps *= 3;
    }

    // Share the sample across components, but visit each component's nonzero
    // taps in native row-major order. Reflection repeats the edge at distance 1.
    double component[Rank] = {};
    #pragma unroll 3
    for (int tap = 0; tap < taps; ++tap) {
        if (tap == taps/2) continue;
        int index = i, code = tap, centers = 0, direction[Rank];
        #pragma unroll
        for (int d = Rank-1; d >= 0; --d) {
            const int sign = code%3-1;
            code /= 3;
            direction[d] = sign;
            centers += sign == 0;
            index += sign < 0 ? left[d] : sign > 0 ? right[d] : 0;
        }
        const double term = sample_nd(src, p.input, index)*p.smooth[centers];
        #pragma unroll
        for (int d = 0; d < Rank; ++d)
            if (direction[d]) component[d] += direction[d] < 0 ? -term : term;
    }
    if (Rank == 1) return component[0];
    return p.intermediate == Pixel::f32 ? magnitude<float>(component) : magnitude<double>(component);
}

__device__ int boundary(int x, int size, int reflect) {
    if (unsigned(x) < unsigned(size)) return x;
    if (!reflect) return x < 0 ? 0 : size-1;
    x %= 2*size;
    if (x < 0) x += 2*size;
    return x < size ? x : 2*size-1-x;
}

// One exceptional double disables symmetric folding across *both* passes of
// the entire frame, even for pixels well outside that sample's neighborhood.
extern "C" __global__ void inspect(const double* src, int n, int* unsafe) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n && (__double_as_longlong(src[i]) & 0x7fffffffffffffffLL) > 0x7fcfffffffffffffLL)
        atomicExch(unsafe, 1);
}

)CUDA" R"CUDA(
__device__ bool vector_lane(int axis, int x, int w, int r) {
    return axis == 0 ? x < w/8*8 : x >= r && x < r+(w-2*r)/8*8;
}

template<class Sample>
__device__ double weighted(int r, const double* weight, bool nd, bool fold, Sample sample) {
    double sum = 0;
    if (fold) {
        const double center = sample(0)*weight[0];
        sum = nd ? center : sum+center;
        for (int k = r; k > 0; --k) sum += (sample(-k)+sample(k))*weight[k];
    } else {
        for (int k = -r; k <= r; ++k) sum += sample(k)*weight[k < 0 ? -k : k];
    }
    return sum;
}

// Match the fast CPU pass: center out, and weight each side before
// adding the pair so two large, finite samples need not overflow.
template<class Sample>
__device__ float weighted_fast(int r, const double* packed, Sample sample) {
    const auto* weight = reinterpret_cast<const float*>(packed);
    float sum = sample(0)*weight[0];
    for (int k = 1; k <= r; ++k) sum += sample(-k)*weight[k] + sample(k)*weight[k];
    return sum;
}

template<bool FromStrip = false>
__device__ double convolve(const void* src, const Layout& s, const Params& p, int i,
                           const double* weight, const int* unsafe) {
    const int axis = p.axis + int(FromStrip);
    const int r = p.radius, length = s.extent[axis], stride = FromStrip ? 1 : s.stride[axis];
    const int pos = axis == 0 ? i/stride : stride == 1 ? i%length : (i/stride)%length;
    if (p.fast) {
        const auto* center = static_cast<const float*>(src)+(FromStrip ? 0 : i);
        return weighted_fast(r, weight, [&](int k) {
            return center[(boundary(pos+k, length, p.reflect)-pos)*stride];
        });
    }
    const int base = i-pos*stride;
    const bool nd = s.rank != 2;
    // The scaled half-kernel follows the unscaled one for 2D byte inputs.
    if (!nd && axis == 0 && p.input == Pixel::u8) weight += r+1;
    const auto sample = [&](int j) {
        const int mapped = boundary(pos+j, length, p.reflect);
        // Address relative to the center after applying the image boundary,
        // not the block boundary. Even repeated reflections stay within +/-r.
        if (FromStrip) return static_cast<const double*>(src)[mapped-pos];
        const int index = base + stride*mapped;
        return nd ? sample_nd(src, p.input, index) : load(src, p.input, index);
    };
    // The ND core always folds pairs, including scalar borders and tails.
    const bool fold = nd || (p.avx && vector_lane(axis, axis == 0 ? base : pos, s.extent[1], r)
                             && (!unsafe || !*unsafe));
    return weighted(r, weight, nd, fold, sample);
}

__device__ double steps(double x, Pixel& type, const Params& p, int first, int end) {
    if (type == Pixel::f32) x = float(x);
    for (int j = first; j < end; ++j) {
        const Step s = p.steps[j];
        switch (s.code) {
        case Code::invert:
            if (type == Pixel::u8) x = 255-x;
            else if (type == Pixel::boolean) x = !x;
            else if (type == Pixel::f32) x = 1.0f-float(x);
            else x = 1.0-x;
            break;
        case Code::greater: x = x > s.parameter; break;
        case Code::scale: x *= s.parameter; break;
        case Code::add: x += s.parameter; break;
        case Code::clamp: x = x < 0 ? 0.0 : x > 1 ? 1.0 : x; break;
        case Code::cast: break;
        case Code::normalize: if (type == Pixel::u8) x *= 1.0/255.0; break;
        }
        type = s.output;
        if (type == Pixel::f32) x = float(x);
    }
    return x;
}

union Strip {
    double precise[block_width+2*paired_radius];
    float fast[block_width+2*paired_radius];
};

__device__ double evaluate(const void* src, const Layout& layout, const Params& p, int i,
                           const double* weights, const int* unsafe, const Strip& strip, Pixel& type) {
    double x;
    if (p.mode == Mode::point || p.mode == Mode::gray)
        x = point(src, p.input, i, p.mode == Mode::gray);
    else if (p.mode == Mode::gradient) {
        if (layout.rank == 2)
            x = type == Pixel::f32 ? gradient_2d<float>(src, layout, p, i) : gradient_2d<double>(src, layout, p, i);
        else if (layout.rank == 1) x = gradient_nd<1>(src, layout, p, i);
        else if (layout.rank == 3) x = gradient_nd<3>(src, layout, p, i);
        else x = gradient_nd<4>(src, layout, p, i);
    } else if (p.pair_axes) {
        const int j = int(threadIdx.x)+p.radius;
        const void* center = p.fast ? static_cast<const void*>(strip.fast+j) : strip.precise+j;
        x = convolve<true>(center, layout, p, i, weights, unsafe);
    } else x = convolve(src, layout, p, i, weights, unsafe);
    return steps(x, type, p, 0, p.count);
}

__device__ void store(void* dst, int i, int n, Pixel type, double x, int* nan_result) {
    // CUDA canonicalizes NaNs. Only floating results need to decline, and
    // only one lane per affected warp needs to update the shared flag.
    // The pointer is uniform; padded lanes vote false before exiting.
    if (nan_result) {
        const int any_nan = __any_sync(0xffffffffu, x != x);
        if (any_nan && threadIdx.x%32 == 0) atomicExch(nan_result, 1);
    }
    if (i >= n) return;
    if (type == Pixel::f32) static_cast<float*>(dst)[i] = float(x);
    else if (type == Pixel::f64) static_cast<double*>(dst)[i] = x;
    else static_cast<unsigned char*>(dst)[i] = static_cast<unsigned char>(x);
}

extern "C" __global__ void transform(const void* src, void* dst, Layout layout, Params p,
                                      const double* weights, const int* unsafe, int* nan_result) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    __shared__ Strip strip;
    if (p.pair_axes) {
        // A linear block may span rows or planes. Stage their actual vertical
        // results plus both halos, preserving the first pass's store rounding.
        const int first = i-int(threadIdx.x)-p.radius;
        for (int t = threadIdx.x; t < block_width+2*p.radius; t += block_width) {
            const int j = first+t;
            if (unsigned(j) < unsigned(layout.pixels)) {
                const double v = convolve(src, layout, p, j, weights, unsafe);
                if (p.fast) strip.fast[t] = float(v);
                else strip.precise[t] = p.intermediate == Pixel::f32 ? float(v) : v;
            }
        }
        // Lanes past the final pixel can still own valid halo samples.
        __syncthreads();
    }
    Pixel type = p.intermediate;
    const double x = i < layout.pixels ? evaluate(src, layout, p, i, weights, unsafe, strip, type) : 0.0;
    if (p.pack) {
        // Keep the partial block participating and pad its final bits with
        // zeros. Combine all ballots into one contiguous store per block.
        constexpr int warps = block_width/32;
        __shared__ unsigned words[warps];
        const unsigned bits = __ballot_sync(0xffffffffu, x != 0);
        if (threadIdx.x%32 == 0) words[threadIdx.x/32] = bits;
        __syncthreads();
        if (threadIdx.x < warps) static_cast<unsigned*>(dst)[blockIdx.x*warps+threadIdx.x] = words[threadIdx.x];
        return;
    }
    store(dst, i, layout.pixels, type, x, nan_result);
}
)CUDA" R"CUDA(
// A warp owns one row of a tile. Evaluate the typed prefix once per shared
// sample, not once for every tap in every consumer. Clip the last tile before
// extending its halo at the image boundary, including repeated reflections.
extern "C" __global__ void stencil(const void* src, void* dst, Layout layout, Params p,
                                    const double* weights, const int*, int* nan_result) {
    extern __shared__ double tile[];
    auto* fast_tile = reinterpret_cast<float*>(tile);
    const int h = layout.extent[0], w = layout.extent[1], r = p.radius;
    const int columns = (w+tile_width-1)/tile_width;
    const int bx = int(blockIdx.x)%columns, by = int(blockIdx.x)/columns;
    const int left = bx*tile_width, top = by*tile_height;
    const int width = w-left < tile_width ? w-left : tile_width;
    const int height = h-top < tile_height ? h-top : tile_height;
    const int pitch = width+2*r, cells = pitch*(height+2*r);
    for (int t = threadIdx.x; t < cells; t += block_width) {
        const int sy = boundary(top+t/pitch-r, h, p.reflect);
        const int sx = boundary(left+t%pitch-r, w, p.reflect);
        Pixel type = p.rgb && p.source == Pixel::u8 ? Pixel::f64 : p.source;
        const double x = point(src, p.source, sy*w+sx, p.rgb);
        const double value = steps(x, type, p, 0, p.prefix);
        if (p.fast) fast_tile[t] = float(value);
        else tile[t] = value;
    }
    __syncthreads();

    const int tx = int(threadIdx.x)%tile_width, ty = int(threadIdx.x)/tile_width;
    const bool valid = tx < width && ty < height;
    const int i = valid ? (top+ty)*w+left+tx : layout.pixels;
    const int local = ty*pitch+tx+r;
    Pixel type = p.intermediate;
    double x = 0;
    if (p.fast) {
        float* vertical = fast_tile+cells;
        for (int t = threadIdx.x; t < height*pitch; t += block_width) {
            const float* center = fast_tile+t+r*pitch;
            vertical[t] = weighted_fast(r, weights, [&](int k) { return center[k*pitch]; });
        }
        __syncthreads();
        if (valid) x = weighted_fast(r, weights, [&](int k) { return vertical[local+k]; });
    } else if (p.mode == Mode::gaussian) {
        double* vertical = tile+cells;
        const double* kernel = weights + (p.input == Pixel::u8 ? r+1 : 0);
        for (int t = threadIdx.x; t < height*pitch; t += block_width) {
            // Halo columns use the *mapped* column's AVX lane, even when
            // reflection sends a vector neighbor into the scalar tail.
            const bool fold = p.avx && vector_lane(0, boundary(left+t%pitch-r, w, p.reflect), w, r);
            const double* center = tile+t+r*pitch;
            const double v = weighted(r, kernel, false, fold, [&](int k) { return center[k*pitch]; });
            vertical[t] = type == Pixel::f32 ? float(v) : v;
        }
        __syncthreads();
        if (valid) {
            const bool fold = p.avx && vector_lane(1, left+tx, w, r);
            const double* center = vertical+local;
            x = weighted(r, weights, false, fold, [&](int k) { return center[k]; });
        }
    } else if (valid) {
        const double* center = tile+pitch+local;
        x = type == Pixel::f32 ? gradient_2d<float>(src, layout, p, i, center, pitch)
                              : gradient_2d<double>(src, layout, p, i, center, pitch);
    }
    if (valid) x = steps(x, type, p, p.prefix, p.count);
    if (p.pack) {
        const unsigned bits = __ballot_sync(0xffffffffu, x != 0);
        if (!tx && valid) static_cast<unsigned*>(dst)[(top+ty)*columns+bx] = bits;
    } else store(dst, i, layout.pixels, type, x, nan_result);
}
)CUDA";
#undef SLIMCV_STRINGIFY
#undef SLIMCV_STRINGIFY_IMPL
#undef SLIMCV_KERNEL_ABI

// The optional native build tool and runtime fallback compile the same
// source with the same precision and optimization settings.
struct Program {
    nvrtcProgram handle{};
    std::unique_ptr<char[]> image;
    std::size_t bytes = 0;

    ~Program() { if (handle) nvrtcDestroyProgram(&handle); }

    nvrtcResult compile(const std::string& arch, bool native) {
        const auto target = (native ? "--gpu-architecture=sm_" : "--gpu-architecture=compute_") + arch;
        // Leave NVRTC's optimizer enabled: reducing compilation effort slows
        // down every subsequent transfer, particularly packed masks.
        const char* options[] = {target.c_str(), "--std=c++14", "--fmad=false", "--ftz=false",
                                 "--prec-div=true", "--prec-sqrt=true"};
        auto status = nvrtcCreateProgram(&handle, kernels, "slimcv.cu", 0, nullptr, nullptr);
        if (status != NVRTC_SUCCESS) return status;
        status = nvrtcCompileProgram(handle, static_cast<int>(std::size(options)), options);
        if (status != NVRTC_SUCCESS) return status;
        status = (native ? nvrtcGetCUBINSize : nvrtcGetPTXSize)(handle, &bytes);
        if (status != NVRTC_SUCCESS) return status;
        if (!bytes) return NVRTC_ERROR_INTERNAL_ERROR;
        image = std::make_unique_for_overwrite<char[]>(bytes);
        return (native ? nvrtcGetCUBIN : nvrtcGetPTX)(handle, image.get());
    }
};

} // namespace slimcv::pipeline::backend::cuda
