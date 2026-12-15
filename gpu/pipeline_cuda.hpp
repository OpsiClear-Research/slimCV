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
    }; \
    struct RemapParams { \
        Pixel src_type, map_type, dst_type; \
        int src_h, src_w, channels, dst_h, dst_w, interp, border; \
        double cval; \
    }; \
    struct BoxIirParams { \
        Pixel type; int h, w, mode, axis, radius; \
        double a1, a2, a3, B, M[9]; double sigma; \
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
)CUDA" R"CUDA(
__device__ bool isfinite_dev(double x) {
    return (__double_as_longlong(x) & 0x7ff0000000000000LL) != 0x7ff0000000000000LL;
}
__device__ double pos_inf_dev() { return __longlong_as_double(0x7ff0000000000000LL); }
__device__ double neg_inf_dev() { return __longlong_as_double(0xfff0000000000000ULL); }
__device__ double qnan_dev() { return __longlong_as_double(0x7ff8000000000000LL); }

__device__ double extend_2d_coord_dev(double c, int length, int border) {
    if (border == 0) return c;
    if (length <= 1) return 0.0;
    const double n = double(length);
    if (c >= 0.0 && c <= n - 1.0) return c;
    if (border == 2) return c < 0.0 ? 0.0 : (c > n - 1.0 ? n - 1.0 : c);
    const double period = 2.0 * n;
    if (c < 0.0) {
        if (c < -period) c = fmod(c, period);
        if (c < -n) return c + period;
        return (c > -1e-15 ? 1e-15 : -c) - 1.0;
    }
    c = fmod(c, period);
    return (c >= n) ? (period - c - 1.0) : c;
}

__device__ int map_border_2d_dev(int x, int length, int border) {
    if (x >= 0 && x < length) return x;
    if (border == 0) return -1;
    if (border == 2) return x < 0 ? 0 : length - 1;
    if (length == 1) return 0;
    const int period = 2 * length;
    x %= period;
    if (x < 0) x += period;
    return x < length ? x : period - 1 - x;
}

__device__ void write_remap_dev(void* dst, Pixel type, int idx, double v) {
    if (type == Pixel::f32) static_cast<float*>(dst)[idx] = float(v);
    else if (type == Pixel::f64) static_cast<double*>(dst)[idx] = v;
    else {
        if (!(v == v) || v <= 0.0) static_cast<unsigned char*>(dst)[idx] = 0;
        else if (v >= 255.0) static_cast<unsigned char*>(dst)[idx] = 255;
        else static_cast<unsigned char*>(dst)[idx] = static_cast<unsigned char>(rint(v));
    }
}

extern "C" __global__ void remap_2d_kernel(const void* src, const void* map_y, const void* map_x,
                                            void* dst, RemapParams p) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_pixels = p.dst_h * p.dst_w;
    if (idx >= dst_pixels) return;
    const int ch = p.channels;
    const int row_elems = p.src_w * ch;
    const double raw_y = p.map_type == Pixel::f64 ? static_cast<const double*>(map_y)[idx]
                                                  : double(static_cast<const float*>(map_y)[idx]);
    const double raw_x = p.map_type == Pixel::f64 ? static_cast<const double*>(map_x)[idx]
                                                  : double(static_cast<const float*>(map_x)[idx]);
    if (!isfinite_dev(raw_y) || !isfinite_dev(raw_x)) {
        for (int k = 0; k < ch; ++k) write_remap_dev(dst, p.dst_type, idx * ch + k, p.cval);
        return;
    }
    const double cy = extend_2d_coord_dev(raw_y, p.src_h, p.border);
    const double cx = extend_2d_coord_dev(raw_x, p.src_w, p.border);
    if (p.border == 0 && (cy < -1.0 || cy > double(p.src_h) || cx < -1.0 || cx > double(p.src_w))) {
        for (int k = 0; k < ch; ++k) write_remap_dev(dst, p.dst_type, idx * ch + k, p.cval);
        return;
    }
    if (p.interp == 0) {
        const int iy = int(floor(cy + 0.5));
        const int ix = int(floor(cx + 0.5));
        const int my = map_border_2d_dev(iy, p.src_h, p.border);
        const int mx = map_border_2d_dev(ix, p.src_w, p.border);
        if (my < 0 || mx < 0) {
            for (int k = 0; k < ch; ++k) write_remap_dev(dst, p.dst_type, idx * ch + k, p.cval);
            return;
        }
        const int sbase = my * row_elems + mx * ch;
        const int dbase = idx * ch;
        for (int k = 0; k < ch; ++k) write_remap_dev(dst, p.dst_type, dbase + k, load(src, p.src_type, sbase + k));
        return;
    }
    if (p.src_type == Pixel::f32 && p.dst_type == Pixel::f32 && p.map_type == Pixel::f32) {
        const float yf = static_cast<const float*>(map_y)[idx];
        const float xf = static_cast<const float*>(map_x)[idx];
        if (xf >= 0.0f && xf < float(p.src_w - 1) && yf >= 0.0f && yf < float(p.src_h - 1)) {
            const float fx = floorf(xf), fy = floorf(yf);
            const float dx = xf - fx, dy = yf - fy;
            const float omx = 1.0f - dx, omy = 1.0f - dy;
            const int ix = int(fx), iy = int(fy);
            const float* s = static_cast<const float*>(src);
            float* d = static_cast<float*>(dst) + idx * ch;
            const int b00 = iy * row_elems + ix * ch;
            for (int k = 0; k < ch; ++k) {
                const float top = omx * s[b00 + k] + dx * s[b00 + ch + k];
                const float bot = omx * s[b00 + row_elems + k] + dx * s[b00 + row_elems + ch + k];
                d[k] = omy * top + dy * bot;
            }
            return;
        }
    }
    const double fy = floor(cy), fx = floor(cx);
    const double dy = cy - fy, dx = cx - fx;
    const double omy = 1.0 - dy, omx = 1.0 - dx;
    const int iy = int(fy), ix = int(fx);
    const int my0 = map_border_2d_dev(iy, p.src_h, p.border);
    const int my1 = map_border_2d_dev(iy + 1, p.src_h, p.border);
    const int mx0 = map_border_2d_dev(ix, p.src_w, p.border);
    const int mx1 = map_border_2d_dev(ix + 1, p.src_w, p.border);
    for (int k = 0; k < ch; ++k) {
        const double v00 = (my0 < 0 || mx0 < 0) ? p.cval : load(src, p.src_type, my0 * row_elems + mx0 * ch + k);
        const double v01 = (my0 < 0 || mx1 < 0) ? p.cval : load(src, p.src_type, my0 * row_elems + mx1 * ch + k);
        const double v10 = (my1 < 0 || mx0 < 0) ? p.cval : load(src, p.src_type, my1 * row_elems + mx0 * ch + k);
        const double v11 = (my1 < 0 || mx1 < 0) ? p.cval : load(src, p.src_type, my1 * row_elems + mx1 * ch + k);
        const double val = omy * (omx * v00 + dx * v01) + dy * (omx * v10 + dx * v11);
        write_remap_dev(dst, p.dst_type, idx * ch + k, val);
    }
}

extern "C" __global__ void box_iir_strip_kernel(const void* src, void* dst, double* scratch, BoxIirParams p) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_elem = p.h * p.w;
    if (p.mode == 0) {
        if (p.radius <= 0) {
            if (idx < n_elem) {
                const double v = load(src, p.type, idx);
                if (p.type == Pixel::f32) static_cast<float*>(dst)[idx] = float(v);
                else static_cast<double*>(dst)[idx] = v;
            }
            return;
        }
        if (p.radius <= 64) {
            if (idx >= n_elem) return;
            const int y = idx / p.w, x = idx % p.w;
            const int len = p.axis == 0 ? p.w : p.h;
            const int pos = p.axis == 0 ? x : y;
            const int stride = p.axis == 0 ? 1 : p.w;
            const int base = p.axis == 0 ? y * p.w : x;
            const int lo = pos > p.radius ? pos - p.radius : 0;
            const int hi = pos + p.radius + 1 < len ? pos + p.radius + 1 : len;
            double sum = 0.0;
            for (int k = lo; k < hi; ++k) sum += load(src, p.type, base + k * stride);
            const double val = sum / double(hi - lo);
            if (p.type == Pixel::f32) static_cast<float*>(dst)[idx] = float(val);
            else static_cast<double*>(dst)[idx] = val;
            return;
        }
        const int n_lines = p.axis == 0 ? p.h : p.w;
        const int len = p.axis == 0 ? p.w : p.h;
        const int stride = p.axis == 0 ? 1 : p.w;
        const int line_stride = p.axis == 0 ? p.w : 1;
        if (idx >= n_lines) return;
        const int base = idx * line_stride;
        double sum = 0.0;
        const int init_hi = p.radius + 1 < len ? p.radius + 1 : len;
        for (int k = 0; k < init_hi; ++k) sum += load(src, p.type, base + k * stride);
        for (int pos = 0; pos < len; ++pos) {
            if (pos > 0) {
                if (pos + p.radius < len) sum += load(src, p.type, base + (pos + p.radius) * stride);
                if (pos - p.radius - 1 >= 0) sum -= load(src, p.type, base + (pos - p.radius - 1) * stride);
            }
            const int lo = pos > p.radius ? pos - p.radius : 0;
            const int hi = pos + p.radius + 1 < len ? pos + p.radius + 1 : len;
            const double val = sum / double(hi - lo);
            if (p.type == Pixel::f32) static_cast<float*>(dst)[base + pos * stride] = float(val);
            else static_cast<double*>(dst)[base + pos * stride] = val;
        }
        return;
    }
    // Young-van-Vliet 3rd-order recursive IIR Gaussian along axis (1 thread per line).
    const int n_lines = p.axis == 0 ? p.h : p.w;
    const int n = p.axis == 0 ? p.w : p.h;
    const int stride = p.axis == 0 ? 1 : p.w;
    const int line_stride = p.axis == 0 ? p.w : 1;
    if (idx >= n_lines || n == 0) return;
    const int base = idx * line_stride;
    if (n == 1) {
        const double v = load(src, p.type, base);
        if (p.type == Pixel::f32) static_cast<float*>(dst)[base] = float(v);
        else static_cast<double*>(dst)[base] = v;
        return;
    }
    double* w = scratch + size_t(idx) * 2 * size_t(n);
    double* w_right = w + n;
    const double a1 = p.a1, a2 = p.a2, a3 = p.a3, B = p.B;
    const bool large_sigma = (3.0 * p.sigma > double(n));
    double mean_val = 0.0;
    if (large_sigma) {
        for (int i = 0; i < n; ++i) mean_val += load(src, p.type, base + i * stride);
        mean_val /= double(n);
    }
    double init_val = large_sigma ? mean_val : load(src, p.type, base + (n - 1) * stride);
    double ap1 = init_val, ap2 = init_val, ap3 = init_val;
    double anti0 = 0.0, anti1 = 0.0, anti2 = 0.0;
    for (int i = n - 1; i >= 0; --i) {
        const double val = B * load(src, p.type, base + i * stride) + a1 * ap1 + a2 * ap2 + a3 * ap3;
        if (i == 0) anti0 = val;
        else if (i == 1) anti1 = val;
        else if (i == 2) anti2 = val;
        ap3 = ap2; ap2 = ap1; ap1 = val;
    }
    double wm1 = anti0, wm2 = anti1, wm3 = n > 2 ? anti2 : anti1;
    for (int i = 0; i < n; ++i) {
        const double val = B * load(src, p.type, base + i * stride) + a1 * wm1 + a2 * wm2 + a3 * wm3;
        w[i] = val;
        wm3 = wm2; wm2 = wm1; wm1 = val;
    }
    for (int i = 0; i < n; ++i) {
        const double val = B * load(src, p.type, base + (n - 1 - i) * stride) + a1 * wm1 + a2 * wm2 + a3 * wm3;
        w_right[i] = val;
        wm3 = wm2; wm2 = wm1; wm1 = val;
    }
    const double u_plus = large_sigma ? mean_val : load(src, p.type, base);
    const double s0 = w_right[n - 1] - u_plus;
    const double s1 = w_right[n - 2] - u_plus;
    const double s2 = (n >= 3 ? w_right[n - 3] : w[n - 1]) - u_plus;
    double yp1 = p.M[0] * s0 + p.M[1] * s1 + p.M[2] * s2 + u_plus;
    double yp2 = p.M[3] * s0 + p.M[4] * s1 + p.M[5] * s2 + u_plus;
    double yp3 = p.M[6] * s0 + p.M[7] * s1 + p.M[8] * s2 + u_plus;
    for (int i = n - 2; i >= 0; --i) {
        const double val = B * w_right[i] + a1 * yp1 + a2 * yp2 + a3 * yp3;
        yp3 = yp2; yp2 = yp1; yp1 = val;
    }
    for (int i = n - 1; i >= 0; --i) {
        const double val = B * w[i] + a1 * yp1 + a2 * yp2 + a3 * yp3;
        if (p.type == Pixel::f32) static_cast<float*>(dst)[base + i * stride] = float(val);
        else static_cast<double*>(dst)[base + i * stride] = val;
        yp3 = yp2; yp2 = yp1; yp1 = val;
    }
}

extern "C" __global__ void parabolic_line_kernel(const void* src, void* dst, Pixel type,
                                                  int outer, int line_len, int inner,
                                                  double scale, int lower_envelope,
                                                  long long* v_buf, double* z_buf) {
    const int line = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_lines = outer * inner;
    if (line >= num_lines || line_len <= 0) return;
    const int base = (line / inner) * (line_len * inner) + (line % inner);
    const int stride = inner;
    const auto read_f = [&](int q) -> double {
        const double val = load(src, type, base + q * stride);
        return lower_envelope ? val : -val;
    };
    const auto write_out = [&](int q, double val) {
        const double res = lower_envelope ? val : -val;
        if (type == Pixel::f32) static_cast<float*>(dst)[base + q * stride] = float(res);
        else static_cast<double*>(dst)[base + q * stride] = res;
    };
    bool has_nan = false, has_neginf = false;
    const double ninf = neg_inf_dev(), pinf = pos_inf_dev();
    for (int q = 0; q < line_len; ++q) {
        const double fq = read_f(q);
        if (fq != fq) { has_nan = true; break; }
        if (fq == ninf) has_neginf = true;
    }
    if (has_nan) {
        const double qn = qnan_dev();
        for (int q = 0; q < line_len; ++q) {
            if (type == Pixel::f32) static_cast<float*>(dst)[base + q * stride] = float(qn);
            else static_cast<double*>(dst)[base + q * stride] = qn;
        }
        return;
    }
    if (has_neginf) {
        for (int q = 0; q < line_len; ++q) write_out(q, ninf);
        return;
    }
    if (scale == 0.0) {
        double best = pinf;
        for (int q = 0; q < line_len; ++q) {
            const double fq = read_f(q);
            if (fq < best) best = fq;
        }
        for (int q = 0; q < line_len; ++q) write_out(q, best);
        return;
    }
    long long* v = v_buf + size_t(line) * size_t(line_len);
    double* z = z_buf + size_t(line) * size_t(line_len + 1);
    int k = 0;
    bool has_hull = false;
    for (int q = 0; q < line_len; ++q) {
        const double fq = read_f(q);
        if (fq == pinf) continue;
        if (!has_hull) {
            v[0] = q;
            z[0] = ninf;
            z[1] = pinf;
            has_hull = true;
            k = 0;
            continue;
        }
        double s = 0.0;
        while (true) {
            const long long p = v[k];
            const double fp = read_f(int(p));
            const double dp = double(p), dq = double(q);
            s = 0.5 * ((dq + dp) + (fq - fp) / (scale * (dq - dp)));
            if (s > z[k] || k == 0) break;
            --k;
        }
        if (s <= z[k]) {
            v[0] = q;
            z[0] = ninf;
            z[1] = pinf;
        } else {
            ++k;
            v[k] = q;
            z[k] = s;
            z[k + 1] = pinf;
        }
    }
    if (!has_hull) {
        for (int q = 0; q < line_len; ++q) write_out(q, pinf);
        return;
    }
    int idx = 0;
    for (int q = 0; q < line_len; ++q) {
        const double dq = double(q);
        while (z[idx + 1] < dq) ++idx;
        const int p = int(v[idx]);
        const double diff = dq - double(p);
        write_out(q, read_f(p) + scale * diff * diff);
    }
}
)CUDA" R"CUDA(
__device__ unsigned short sat_add_u16_dev(unsigned short a, unsigned short b) {
    const unsigned int s = unsigned(a) + unsigned(b);
    return static_cast<unsigned short>(s > 65535u ? 65535u : s);
}

extern "C" __global__ void sgm_pass_kernel(const unsigned short* cost, unsigned int* agg,
                                            int height, int width, int disp_count,
                                            int dx, int dy, unsigned short p1, unsigned short p2) {
    extern __shared__ unsigned short smem[];
    unsigned short* prev = smem;
    unsigned short* curr = smem + disp_count;
    unsigned short* red = smem + 2 * disp_count;
    const int s = int(blockIdx.x);
    int x0 = 0, y0 = 0;
    if (dy == 0) {
        if (s >= height) return;
        y0 = s;
        x0 = dx > 0 ? 0 : width - 1;
    } else if (dx == 0) {
        if (s >= width) return;
        x0 = s;
        y0 = dy > 0 ? 0 : height - 1;
    } else {
        if (s >= width + height - 1) return;
        if (s < width) {
            x0 = s;
            y0 = dy > 0 ? 0 : height - 1;
        } else {
            x0 = dx > 0 ? 0 : width - 1;
            y0 = (dy > 0 ? 1 : 0) + (s - width);
        }
    }
    const int sx = dx > 0 ? (width - 1 - x0) : (dx < 0 ? x0 : width);
    const int sy = dy > 0 ? (height - 1 - y0) : (dy < 0 ? y0 : height);
    const int len = 1 + (dx == 0 ? sy : dy == 0 ? sx : (sx < sy ? sx : sy));
    const int tid = int(threadIdx.x);
    const int bdim = int(blockDim.x);

    {
        const int pix = y0 * width + x0;
        const int off = pix * disp_count;
        for (int d = tid; d < disp_count; d += bdim) {
            const unsigned short c = cost[off + d];
            prev[d] = c;
            agg[off + d] += unsigned(c);
        }
    }
    __syncthreads();

    for (int t = 1; t < len; ++t) {
        unsigned short local_min = 0xFFFFu;
        for (int d = tid; d < disp_count; d += bdim) {
            const unsigned short v = prev[d];
            if (v < local_min) local_min = v;
        }
        red[tid] = local_min;
        __syncthreads();
        for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
            if (tid < stride && red[tid + stride] < red[tid]) red[tid] = red[tid + stride];
            __syncthreads();
        }
        const unsigned short m_prev = red[0];
        const unsigned short p2_base = sat_add_u16_dev(m_prev, p2);
        const int x = x0 + t * dx;
        const int y = y0 + t * dy;
        const int off = (y * width + x) * disp_count;
        for (int d = tid; d < disp_count; d += bdim) {
            const unsigned short c0 = prev[d];
            const unsigned short cl = d > 0 ? sat_add_u16_dev(prev[d - 1], p1) : 0xFFFFu;
            const unsigned short cr = d + 1 < disp_count ? sat_add_u16_dev(prev[d + 1], p1) : 0xFFFFu;
            unsigned short m_step = c0 < p2_base ? c0 : p2_base;
            if (cl < m_step) m_step = cl;
            if (cr < m_step) m_step = cr;
            const unsigned short diff = static_cast<unsigned short>(m_step - m_prev);
            const unsigned short val = sat_add_u16_dev(cost[off + d], diff);
            curr[d] = val;
            agg[off + d] += unsigned(val);
        }
        __syncthreads();
        for (int d = tid; d < disp_count; d += bdim) prev[d] = curr[d];
        __syncthreads();
    }
}

extern "C" __global__ void tiled_knn_l2_popcnt_kernel(
    const void* queries, int n_queries,
    const void* database, int n_db,
    int dim, int k, int metric,
    long long* out_indices, double* out_distances) {
    const int tx = int(threadIdx.x);
    const int ty = int(threadIdx.y);
    const int qb = int(blockIdx.x) * 16;
    const int q_idx = qb + ty;

    __shared__ double tile_dist[16][16];
    __shared__ float sq[16][32];
    __shared__ float sd[16][32];
    __shared__ unsigned int hq[16][8];
    __shared__ unsigned int hd[16][8];

    double best_d[64];
    long long best_i[64];
    int count = 0;
    if (tx == 0 && q_idx < n_queries) {
        for (int c = 0; c < k; ++c) {
            best_d[c] = pos_inf_dev();
            best_i[c] = -1;
        }
    }

    const float* qf = static_cast<const float*>(queries);
    const float* df = static_cast<const float*>(database);
    const unsigned char* qb_u8 = static_cast<const unsigned char*>(queries);
    const unsigned char* db_u8 = static_cast<const unsigned char*>(database);

    for (int db_base = 0; db_base < n_db; db_base += 16) {
        const int bd = n_db - db_base < 16 ? (n_db - db_base) : 16;
        if (metric == 2) {
            unsigned int acc = 0;
            for (int d_base = 0; d_base < dim; d_base += 32) {
                const int remain = dim - d_base;
                const int words = remain >= 32 ? 8 : (remain + 3) / 4;
                if (tx < words) {
                    unsigned int qword = 0, dword = 0;
                    const int byte_off = d_base + tx * 4;
                    if (q_idx < n_queries) {
                        for (int b = 0; b < 4 && byte_off + b < dim; ++b)
                            qword |= unsigned(qb_u8[size_t(q_idx) * dim + byte_off + b]) << (b * 8);
                    }
                    if (db_base + ty < n_db) {
                        for (int b = 0; b < 4 && byte_off + b < dim; ++b)
                            dword |= unsigned(db_u8[size_t(db_base + ty) * dim + byte_off + b]) << (b * 8);
                    }
                    hq[ty][tx] = qword;
                    hd[ty][tx] = dword;
                }
                __syncthreads();
                for (int w = 0; w < words; ++w) acc += __popc(hq[ty][w] ^ hd[tx][w]);
                __syncthreads();
            }
            tile_dist[ty][tx] = double(acc);
        } else {
            float acc = 0.0f;
            for (int d_base = 0; d_base < dim; d_base += 32) {
                const int chunk = dim - d_base < 32 ? (dim - d_base) : 32;
                for (int c = tx; c < chunk; c += 16) {
                    sq[ty][c] = (q_idx < n_queries) ? qf[size_t(q_idx) * dim + d_base + c] : 0.0f;
                    sd[ty][c] = (db_base + ty < n_db) ? df[size_t(db_base + ty) * dim + d_base + c] : 0.0f;
                }
                __syncthreads();
                for (int c = 0; c < chunk; ++c) {
                    const float diff = sq[ty][c] - sd[tx][c];
                    acc += diff * diff;
                }
                __syncthreads();
            }
            tile_dist[ty][tx] = double(acc);
        }
        __syncthreads();

        if (tx == 0 && q_idx < n_queries) {
            for (int j = 0; j < bd; ++j) {
                const double d = tile_dist[ty][j];
                const long long idx = db_base + j;
                if (count < k) {
                    int pos = count++;
                    while (pos > 0 && (d < best_d[pos - 1] || (d == best_d[pos - 1] && idx < best_i[pos - 1]))) {
                        best_d[pos] = best_d[pos - 1];
                        best_i[pos] = best_i[pos - 1];
                        --pos;
                    }
                    best_d[pos] = d;
                    best_i[pos] = idx;
                } else if (d < best_d[k - 1] || (d == best_d[k - 1] && idx < best_i[k - 1])) {
                    int pos = k - 1;
                    while (pos > 0 && (d < best_d[pos - 1] || (d == best_d[pos - 1] && idx < best_i[pos - 1]))) {
                        best_d[pos] = best_d[pos - 1];
                        best_i[pos] = best_i[pos - 1];
                        --pos;
                    }
                    best_d[pos] = d;
                    best_i[pos] = idx;
                }
            }
        }
        __syncthreads();
    }

    if (tx == 0 && q_idx < n_queries) {
        const size_t out_off = size_t(q_idx) * size_t(k);
        for (int c = 0; c < k; ++c) {
            out_indices[out_off + c] = best_i[c];
            double dist = best_d[c];
            if (metric == 0 && best_i[c] >= 0) dist = root(dist > 0.0 ? dist : 0.0);
            out_distances[out_off + c] = dist;
        }
    }
}

__device__ double gmg_sample_coarse(const void* u_c, Pixel type, int rc, int cc, int hc, int wc, int dirichlet_bc) {
    if (rc < 0 || rc >= hc || cc < 0 || cc >= wc) {
        if (dirichlet_bc) return 0.0;
        const int rr = rc < 0 ? 0 : (rc >= hc ? hc - 1 : rc);
        const int cr = cc < 0 ? 0 : (cc >= wc ? wc - 1 : cc);
        return load(u_c, type, rr * wc + cr);
    }
    return load(u_c, type, rc * wc + cc);
}

extern "C" __global__ void gmg_rb_smooth_kernel(
    void* u_fine, const void* rhs_fine, const void* u_coarse, Pixel type,
    int h, int w, int hc, int wc,
    double alpha, double inv_h2, double inv_h2_end_r, double inv_h2_end_c,
    int dirichlet_bc, int color) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= h * w) return;
    const int row = idx / w;
    const int col = idx % w;

    if (color < 0) {
        const bool r_odd = (row & 1) != 0;
        const bool c_odd = (col & 1) != 0;
        const int rc0 = row / 2 - (r_odd ? 0 : 1);
        const int cc0 = col / 2 - (c_odd ? 0 : 1);
        double corr = 0.0;
        if (r_odd && c_odd) {
            corr = gmg_sample_coarse(u_coarse, type, rc0, cc0, hc, wc, dirichlet_bc);
        } else if (r_odd && !c_odd) {
            corr = 0.5 * (gmg_sample_coarse(u_coarse, type, rc0, cc0, hc, wc, dirichlet_bc) +
                          gmg_sample_coarse(u_coarse, type, rc0, cc0 + 1, hc, wc, dirichlet_bc));
        } else if (!r_odd && c_odd) {
            corr = 0.5 * (gmg_sample_coarse(u_coarse, type, rc0, cc0, hc, wc, dirichlet_bc) +
                          gmg_sample_coarse(u_coarse, type, rc0 + 1, cc0, hc, wc, dirichlet_bc));
        } else {
            corr = 0.25 * (gmg_sample_coarse(u_coarse, type, rc0, cc0, hc, wc, dirichlet_bc) +
                           gmg_sample_coarse(u_coarse, type, rc0, cc0 + 1, hc, wc, dirichlet_bc) +
                           gmg_sample_coarse(u_coarse, type, rc0 + 1, cc0, hc, wc, dirichlet_bc) +
                           gmg_sample_coarse(u_coarse, type, rc0 + 1, cc0 + 1, hc, wc, dirichlet_bc));
        }
        if (type == Pixel::f32) static_cast<float*>(u_fine)[idx] += float(corr);
        else static_cast<double*>(u_fine)[idx] += corr;
        return;
    }

    if (((row ^ col) & 1) != color) return;
    double nbr = 0.0;
    if (row > 0) nbr += load(u_fine, type, idx - w);
    if (row + 1 < h) nbr += load(u_fine, type, idx + w);
    if (col > 0) nbr += load(u_fine, type, idx - 1);
    if (col + 1 < w) nbr += load(u_fine, type, idx + 1);
    const double r_beg = (row > 0 || dirichlet_bc) ? inv_h2 : 0.0;
    const double r_end = (row + 1 < h) ? inv_h2 : (dirichlet_bc ? inv_h2_end_r : 0.0);
    const double c_beg = (col > 0 || dirichlet_bc) ? inv_h2 : 0.0;
    const double c_end = (col + 1 < w) ? inv_h2 : (dirichlet_bc ? inv_h2_end_c : 0.0);
    const double diag = alpha + r_beg + r_end + c_beg + c_end;
    const double val = (load(rhs_fine, type, idx) + inv_h2 * nbr) / diag;
    if (type == Pixel::f32) static_cast<float*>(u_fine)[idx] = float(val);
    else static_cast<double*>(u_fine)[idx] = val;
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
