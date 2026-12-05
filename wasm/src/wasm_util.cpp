#include "wasm_capi_detail.hpp"
#include "wasm_ndarray.hpp"
#include "wasm_execution.hpp"
#include "slimcv/array_views.hpp"
#include "slimcv/compare_images.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/crop.hpp"
#include "slimcv/image.hpp"
#include "slimcv/label_points.hpp"
#include "slimcv/map_array.hpp"
#include "slimcv/montage.hpp"
#include "slimcv/random_noise.hpp"
#include "slimcv/regular_grid.hpp"
#include "slimcv/regular_seeds.hpp"
#include "slimcv/slice_along_axes.hpp"
#include "slimcv/unique_rows.hpp"
#include <emscripten/bind.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv::wasm::util {
namespace {

std::vector<std::ptrdiff_t> dense_byte_strides(const std::vector<std::size_t>& shape, std::size_t itemsize) {
    std::vector<std::ptrdiff_t> strides(shape.size(), 0);
    std::ptrdiff_t s = static_cast<std::ptrdiff_t>(itemsize);
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = s;
        s *= static_cast<std::ptrdiff_t>(shape[i]);
    }
    return strides;
}

CropView make_crop_view(const WasmInputView& v) {
    const std::size_t itemsize = dtype_size(v.dtype);
    std::vector<std::ptrdiff_t> sh(v.shape.size());
    for (std::size_t i = 0; i < v.shape.size(); ++i) {
        sh[i] = static_cast<std::ptrdiff_t>(v.shape[i]);
    }
    return CropView{v.ptr, std::move(sh), dense_byte_strides(v.shape, itemsize), itemsize};
}

WasmArray materialize_crop_view(const CropView& cv, WasmDType dt) {
    std::vector<std::size_t> out_shape(cv.shape.size());
    for (std::size_t i = 0; i < cv.shape.size(); ++i) {
        out_shape[i] = static_cast<std::size_t>(cv.shape[i]);
    }
    WasmArray out(dt, out_shape);
    const std::size_t n = out.numel();
    if (n == 0) {
        return out;
    }
    if (cv.shape.empty()) {
        std::memcpy(out.bytes.data(), cv.data, cv.itemsize);
        return out;
    }
    const std::size_t rank = cv.shape.size();
    std::vector<std::ptrdiff_t> idx(rank, 0);
    const auto* base = static_cast<const unsigned char*>(cv.data);
    unsigned char* dst = out.bytes.data();
    for (std::size_t elem = 0; elem < n; ++elem) {
        std::ptrdiff_t off = 0;
        for (std::size_t d = 0; d < rank; ++d) {
            off += idx[d] * cv.strides[d];
        }
        std::memcpy(dst + elem * cv.itemsize, base + off, cv.itemsize);
        for (std::size_t d = rank; d-- > 0;) {
            if (++idx[d] < cv.shape[d]) {
                break;
            }
            idx[d] = 0;
        }
    }
    return out;
}

template <typename A, typename B, typename O>
void compare_fallback_elemwise(const A* a, const B* b, O* out, std::size_t n, int method) {
    if (method == 0) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = std::fabs(static_cast<O>(b[i]) - static_cast<O>(a[i]));
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = static_cast<O>(0.5) * (static_cast<O>(b[i]) + static_cast<O>(a[i]));
        }
    }
}

void compare_fallback_checkerboard(const void* first_ptr, PixelType first_dt,
                                   const void* second_ptr, PixelType second_dt,
                                   void* out_ptr, std::size_t rows, std::size_t cols,
                                   std::size_t row_step, std::size_t col_step,
                                   std::size_t row_tiles, std::size_t col_tiles) {
    auto read_f64 = [](const void* p, PixelType dt, std::size_t idx) -> double {
        if (dt == PixelType::float32) {
            return static_cast<double>(static_cast<const float*>(p)[idx]);
        }
        return static_cast<const double*>(p)[idx];
    };
    const std::size_t covered_rows = (row_tiles && col_tiles) ? row_step * row_tiles : 0;
    const std::size_t covered_cols = (row_tiles && col_tiles) ? col_step * col_tiles : 0;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const std::size_t idx = r * cols + c;
            bool use_first = false;
            if (r < covered_rows && c < covered_cols && row_step > 0 && col_step > 0) {
                use_first = ((r / row_step) + (c / col_step)) % 2 == 0;
            }
            const double v = use_first ? read_f64(first_ptr, first_dt, idx)
                                       : read_f64(second_ptr, second_dt, idx);
            if (first_dt == PixelType::float32) {
                static_cast<float*>(out_ptr)[idx] = static_cast<float>(v);
            } else {
                static_cast<double*>(out_ptr)[idx] = v;
            }
        }
    }
}

template <typename T>
std::vector<std::uint64_t> extract_map_words(const void* ptr, std::size_t n) {
    std::vector<std::uint64_t> words(n);
    const auto* p = static_cast<const T*>(ptr);
    for (std::size_t i = 0; i < n; ++i) {
        words[i] = static_cast<std::uint64_t>(p[i]);
    }
    return words;
}

std::vector<std::uint64_t> extract_words_by_dtype(const void* ptr, std::size_t n, WasmDType dt) {
    switch (dt) {
        case WasmDType::UInt8: return extract_map_words<std::uint8_t>(ptr, n);
        case WasmDType::Int8: return extract_map_words<std::int8_t>(ptr, n);
        case WasmDType::UInt16: return extract_map_words<std::uint16_t>(ptr, n);
        case WasmDType::Int16: return extract_map_words<std::int16_t>(ptr, n);
        case WasmDType::UInt32: return extract_map_words<std::uint32_t>(ptr, n);
        case WasmDType::Int32: return extract_map_words<std::int32_t>(ptr, n);
        case WasmDType::UInt64: return extract_map_words<std::uint64_t>(ptr, n);
        case WasmDType::Int64: return extract_map_words<std::int64_t>(ptr, n);
        default:
            throw std::invalid_argument("map_array requires integer dtype for input_arr and input_vals");
    }
}

unsigned dtype_bits(WasmDType dt) {
    return static_cast<unsigned>(dtype_size(dt) * 8);
}

detail::RegularSeedsType to_seeds_type(WasmDType dt) {
    switch (dt) {
        case WasmDType::Bool: return detail::RegularSeedsType::boolean;
        case WasmDType::UInt8: return detail::RegularSeedsType::u8;
        case WasmDType::Int8: return detail::RegularSeedsType::i8;
        case WasmDType::UInt16: return detail::RegularSeedsType::u16;
        case WasmDType::Int16: return detail::RegularSeedsType::i16;
        case WasmDType::UInt32: return detail::RegularSeedsType::u32;
        case WasmDType::Int32: return detail::RegularSeedsType::i32;
        case WasmDType::UInt64: return detail::RegularSeedsType::u64;
        case WasmDType::Int64: return detail::RegularSeedsType::i64;
        case WasmDType::Float32: return detail::RegularSeedsType::f32;
        case WasmDType::Float64: return detail::RegularSeedsType::f64;
        default:
            throw std::invalid_argument("Unsupported regular_seeds output dtype");
    }
}

#ifdef __wasm_simd128__
template <std::size_t LaneBytes, std::size_t ElementBytes, std::size_t N>
inline void transpose_shuffle_stage(v128_t (&vectors)[N]) {
    constexpr std::size_t group = LaneBytes / ElementBytes;
    v128_t shuffled[N];

    // Each stage combines two groups of rows and doubles the lane width.
    for (std::size_t base = 0; base < N; base += 2 * group) {
        for (std::size_t i = 0; i < group; ++i) {
            const v128_t a = vectors[base + i];
            const v128_t b = vectors[base + group + i];
            auto& lo = shuffled[base + 2 * i];
            auto& hi = shuffled[base + 2 * i + 1];

            if constexpr (LaneBytes == 1) {
                lo = wasm_i8x16_shuffle(
                    a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
                hi = wasm_i8x16_shuffle(
                    a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
            } else if constexpr (LaneBytes == 2) {
                lo = wasm_i16x8_shuffle(a, b, 0, 8, 1, 9, 2, 10, 3, 11);
                hi = wasm_i16x8_shuffle(a, b, 4, 12, 5, 13, 6, 14, 7, 15);
            } else if constexpr (LaneBytes == 4) {
                lo = wasm_i32x4_shuffle(a, b, 0, 4, 1, 5);
                hi = wasm_i32x4_shuffle(a, b, 2, 6, 3, 7);
            } else {
                lo = wasm_i64x2_shuffle(a, b, 0, 2);
                hi = wasm_i64x2_shuffle(a, b, 1, 3);
            }
        }
    }

    for (std::size_t i = 0; i < N; ++i) {
        vectors[i] = shuffled[i];
    }
}

template <std::size_t ElementBytes>
inline void transpose_simd_block(
    const std::uint8_t* src,
    std::uint8_t* dst,
    std::size_t src_stride,
    std::size_t dst_stride
) {
    constexpr std::size_t block = 16 / ElementBytes;
    v128_t vectors[block];
    for (std::size_t i = 0; i < block; ++i) {
        vectors[i] = wasm_v128_load(src + i * src_stride);
    }

    if constexpr (ElementBytes == 1) {
        transpose_shuffle_stage<1, ElementBytes>(vectors);
    }
    if constexpr (ElementBytes <= 2) {
        transpose_shuffle_stage<2, ElementBytes>(vectors);
    }
    if constexpr (ElementBytes <= 4) {
        transpose_shuffle_stage<4, ElementBytes>(vectors);
    }
    transpose_shuffle_stage<8, ElementBytes>(vectors);

    for (std::size_t i = 0; i < block; ++i) {
        wasm_v128_store(dst + i * dst_stride, vectors[i]);
    }
}
#endif

template <std::size_t ElementBytes>
void transpose_tiles(
    const std::uint8_t* src,
    std::uint8_t* dst,
    std::size_t rows,
    std::size_t cols
) {
    constexpr std::size_t tile = ElementBytes >= 8 ? 16 : 32;
    const std::size_t src_stride = cols * ElementBytes;
    const std::size_t dst_stride = rows * ElementBytes;
    const std::size_t tile_rows = (rows - 1) / tile + 1;

    const auto copy_tile_rows = [&](std::size_t beg, std::size_t end, std::size_t) {
        for (std::size_t tile_row = beg; tile_row < end; ++tile_row) {
            const std::size_t row_begin = tile_row * tile;
            const std::size_t row_count = rows - row_begin < tile ? rows - row_begin : tile;
            const std::size_t row_end = row_begin + row_count;

            for (std::size_t col_begin = 0; col_begin < cols;) {
                const std::size_t col_count = cols - col_begin < tile ? cols - col_begin : tile;
                const std::size_t col_end = col_begin + col_count;
                std::size_t simd_row_end = row_begin;
                std::size_t simd_col_end = col_begin;

#ifdef __wasm_simd128__
                if constexpr (ElementBytes < 16) {
                    constexpr std::size_t block = 16 / ElementBytes;
                    simd_row_end = row_begin + row_count / block * block;
                    simd_col_end = col_begin + col_count / block * block;

                    for (std::size_t row = row_begin; row < simd_row_end; row += block) {
                        for (std::size_t col = col_begin; col < simd_col_end; col += block) {
                            transpose_simd_block<ElementBytes>(
                                src + row * src_stride + col * ElementBytes,
                                dst + col * dst_stride + row * ElementBytes,
                                src_stride,
                                dst_stride
                            );
                        }
                    }
                }
#endif

                for (std::size_t row = row_begin; row < row_end; ++row) {
                    const std::size_t first_col = row < simd_row_end ? simd_col_end : col_begin;
                    for (std::size_t col = first_col; col < col_end; ++col) {
                        const auto* in = src + row * src_stride + col * ElementBytes;
                        auto* out_p = dst + col * dst_stride + row * ElementBytes;
#ifdef __wasm_simd128__
                        if constexpr (ElementBytes == 16) {
                            wasm_v128_store(out_p, wasm_v128_load(in));
                        } else
#endif
                        {
                            for (std::size_t byte = 0; byte < ElementBytes; ++byte) {
                                out_p[byte] = in[byte];
                            }
                        }
                    }
                }
                col_begin = col_end;
            }
        }
    };

    const auto threads = slimcv::get_num_threads();
    if (rows * cols >= 65536 && threads > 1) {
        slimcv::detail::partition(tile_rows, threads, copy_tile_rows);
    } else {
        copy_tile_rows(0, tile_rows, 0);
    }
}

} // namespace

WasmArray util_convert(std::uintptr_t ptr, int src_dtype_code, const std::vector<double>& shape_js,
                       int dst_dtype_code, std::uintptr_t out_flags_ptr) {
    auto view = WasmInputView::from_wasm_heap(ptr, src_dtype_code, shape_js);
    const WasmDType dst_dt = static_cast<WasmDType>(dst_dtype_code);
    const PixelType src_pt = to_pixel_type(view.dtype);
    const PixelType dst_pt = to_pixel_type(dst_dt);
    WasmArray out(dst_dt, view.shape);

    if (out_flags_ptr == 0 && view.n > 0) {
        const int threads = (view.n >= 65536) ? slimcv::get_num_threads() : 1;
        if (view.dtype == WasmDType::UInt8 && dst_dt == WasmDType::Float64) {
            constexpr double inv255 = 1.0 / 255.0;
            const auto* src = view.as_typed<std::uint8_t>();
            auto* dst = out.mut_ptr<double>();
#ifdef __wasm_simd128__
            const std::size_t quads = view.n / 4;
            slimcv::detail::partition(quads, threads, [&](std::size_t q_beg, std::size_t q_end, std::size_t) {
                const v128_t zero = wasm_i8x16_splat(0);
                const v128_t scale = wasm_f64x2_splat(inv255);
                for (std::size_t q = q_beg; q < q_end; ++q) {
                    const std::size_t i = q * 4;
                    const v128_t b = wasm_v128_load32_zero(src + i);
                    const v128_t u32 = wasm_i8x16_shuffle(b, zero, 0,16,16,16, 1,16,16,16, 2,16,16,16, 3,16,16,16);
                    wasm_v128_store(dst + i, wasm_f64x2_mul(wasm_f64x2_convert_low_i32x4(u32), scale));
                    wasm_v128_store(dst + i + 2, wasm_f64x2_mul(
                        wasm_f64x2_convert_low_i32x4(wasm_i32x4_shuffle(u32, u32, 2, 3, 0, 1)), scale));
                }
            });
            for (std::size_t i = quads * 4; i < view.n; ++i) {
                dst[i] = static_cast<double>(src[i]) * inv255;
            }
#else
            slimcv::detail::partition(view.n, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
                for (std::size_t i = beg; i < end; ++i) dst[i] = static_cast<double>(src[i]) * inv255;
            });
#endif
            return out;
        }
        if (view.dtype == WasmDType::UInt8 && dst_dt == WasmDType::Float32) {
            constexpr float inv255 = static_cast<float>(1.0 / 255.0);
            const auto* src = view.as_typed<std::uint8_t>();
            auto* dst = out.mut_ptr<float>();
#ifdef __wasm_simd128__
            const std::size_t quads = view.n / 4;
            slimcv::detail::partition(quads, threads, [&](std::size_t q_beg, std::size_t q_end, std::size_t) {
                const v128_t zero = wasm_i8x16_splat(0);
                const v128_t scale = wasm_f32x4_splat(inv255);
                for (std::size_t q = q_beg; q < q_end; ++q) {
                    const std::size_t i = q * 4;
                    const v128_t b = wasm_v128_load32_zero(src + i);
                    const v128_t u32 = wasm_i8x16_shuffle(b, zero, 0,16,16,16, 1,16,16,16, 2,16,16,16, 3,16,16,16);
                    wasm_v128_store(dst + i, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(u32), scale));
                }
            });
            for (std::size_t i = quads * 4; i < view.n; ++i) {
                dst[i] = static_cast<float>(src[i]) * inv255;
            }
#else
            slimcv::detail::partition(view.n, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
                for (std::size_t i = beg; i < end; ++i) dst[i] = static_cast<float>(src[i]) * inv255;
            });
#endif
            return out;
        }
        if (view.dtype == WasmDType::Float32 && dst_dt == WasmDType::Float64) {
            const auto* src = view.as_typed<float>();
            auto* dst = out.mut_ptr<double>();
#ifdef __wasm_simd128__
            const std::size_t quads = view.n / 4;
            slimcv::detail::partition(quads, threads, [&](std::size_t q_beg, std::size_t q_end, std::size_t) {
                for (std::size_t q = q_beg; q < q_end; ++q) {
                    const std::size_t i = q * 4;
                    const v128_t vf = wasm_v128_load(src + i);
                    wasm_v128_store(dst + i, wasm_f64x2_promote_low_f32x4(vf));
                    wasm_v128_store(dst + i + 2, wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(vf, vf, 2, 3, 0, 1)));
                }
            });
            for (std::size_t i = quads * 4; i < view.n; ++i) dst[i] = static_cast<double>(src[i]);
#else
            slimcv::detail::partition(view.n, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
                for (std::size_t i = beg; i < end; ++i) dst[i] = static_cast<double>(src[i]);
            });
#endif
            return out;
        }
        if (view.dtype == WasmDType::Float64 && dst_dt == WasmDType::Float32) {
            const auto* src = view.as_typed<double>();
            auto* dst = out.mut_ptr<float>();
#ifdef __wasm_simd128__
            const std::size_t quads = view.n / 4;
            slimcv::detail::partition(quads, threads, [&](std::size_t q_beg, std::size_t q_end, std::size_t) {
                for (std::size_t q = q_beg; q < q_end; ++q) {
                    const std::size_t i = q * 4;
                    const v128_t lo = wasm_f32x4_demote_f64x2_zero(wasm_v128_load(src + i));
                    const v128_t hi = wasm_f32x4_demote_f64x2_zero(wasm_v128_load(src + i + 2));
                    wasm_v128_store(dst + i, wasm_i32x4_shuffle(lo, hi, 0, 1, 4, 5));
                }
            });
            for (std::size_t i = quads * 4; i < view.n; ++i) dst[i] = static_cast<float>(src[i]);
#else
            slimcv::detail::partition(view.n, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
                for (std::size_t i = beg; i < end; ++i) dst[i] = static_cast<float>(src[i]);
            });
#endif
            return out;
        }
    }

    const ConversionInfo info = slimcv::convert_into(view.ptr, out.bytes.data(), view.n, src_pt, dst_pt);
    if (out_flags_ptr != 0) {
        auto* flags = reinterpret_cast<double*>(out_flags_ptr);
        flags[0] = info.downcast_without_scaling ? 1.0 : 0.0;
        flags[1] = info.nan_to_integer ? 1.0 : 0.0;
        flags[2] = info.floating_overflow ? 1.0 : 0.0;
        flags[3] = info.floating_underflow ? 1.0 : 0.0;
        flags[4] = info.invalid_float_cast ? 1.0 : 0.0;
        const bool is_unsigned = (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8 ||
                                  view.dtype == WasmDType::UInt16 || view.dtype == WasmDType::UInt32 ||
                                  view.dtype == WasmDType::UInt64);
        flags[5] = is_unsigned ? static_cast<double>(info.maximum_unsigned)
                               : static_cast<double>(info.maximum_signed);
    }
    return out;
}

namespace {
int invert_buffer_impl(const void* src_ptr, void* dst_ptr, std::size_t n, WasmDType dtype, bool signed_float) {
    if (n == 0) {
        return 0;
    }
    const int threads = (n >= 65536) ? slimcv::get_num_threads() : 1;
    switch (dtype) {
        case WasmDType::Bool: {
            const auto* src = static_cast<const std::uint8_t*>(src_ptr);
            auto* dst = static_cast<std::uint8_t*>(dst_ptr);
#ifdef __wasm_simd128__
            const std::size_t chunks = n / 16;
            slimcv::detail::partition(chunks, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
                const v128_t zero = wasm_i8x16_splat(0);
                const v128_t one = wasm_i8x16_splat(1);
                for (std::size_t c = beg; c < end; ++c) {
                    const std::size_t i = c * 16;
                    const v128_t v = wasm_v128_load(src + i);
                    wasm_v128_store(dst + i, wasm_v128_and(wasm_i8x16_eq(v, zero), one));
                }
            });
            for (std::size_t i = chunks * 16; i < n; ++i) dst[i] = src[i] ? 0 : 1;
#else
            for (std::size_t i = 0; i < n; ++i) dst[i] = src[i] ? 0 : 1;
#endif
            return 0;
        }
        case WasmDType::UInt8:
        case WasmDType::Int8:
        case WasmDType::UInt16:
        case WasmDType::Int16:
        case WasmDType::UInt32:
        case WasmDType::Int32:
        case WasmDType::UInt64:
        case WasmDType::Int64: {
            const std::size_t total_bytes = n * dtype_size(dtype);
            const auto* src = static_cast<const std::uint8_t*>(src_ptr);
            auto* dst = static_cast<std::uint8_t*>(dst_ptr);
#ifdef __wasm_simd128__
            const std::size_t blocks = total_bytes / 64;
            const auto invert_blocks = [&](std::size_t beg, std::size_t end, std::size_t) {
                for (std::size_t block = beg; block < end; ++block) {
                    const auto* in = src + block * 64;
                    auto* out_p = dst + block * 64;
                    wasm_v128_store(out_p,      wasm_v128_not(wasm_v128_load(in)));
                    wasm_v128_store(out_p + 16, wasm_v128_not(wasm_v128_load(in + 16)));
                    wasm_v128_store(out_p + 32, wasm_v128_not(wasm_v128_load(in + 32)));
                    wasm_v128_store(out_p + 48, wasm_v128_not(wasm_v128_load(in + 48)));
                }
            };

            if (threads == 1) {
                invert_blocks(0, blocks, 0);
            } else if (blocks != 0) {
                slimcv::detail::partition(blocks, threads, invert_blocks);
            }

            std::size_t i = blocks * 64;
            for (; total_bytes - i >= 16; i += 16) {
                wasm_v128_store(dst + i, wasm_v128_not(wasm_v128_load(src + i)));
            }
            for (; i < total_bytes; ++i) {
                dst[i] = static_cast<std::uint8_t>(~src[i]);
            }
#else
            for (std::size_t i = 0; i < total_bytes; ++i) {
                dst[i] = static_cast<std::uint8_t>(~src[i]);
            }
#endif
            return 0;
        }
        case WasmDType::Float32: {
            const auto* src = static_cast<const float*>(src_ptr);
            auto* dst = static_cast<float*>(dst_ptr);
#ifdef __wasm_simd128__
            const std::size_t quads = n / 4;
            slimcv::detail::partition(quads, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
                const v128_t one = wasm_f32x4_splat(1.0f);
                for (std::size_t q = beg; q < end; ++q) {
                    const std::size_t i = q * 4;
                    const v128_t v = wasm_v128_load(src + i);
                    wasm_v128_store(dst + i, signed_float ? wasm_f32x4_neg(v) : wasm_f32x4_sub(one, v));
                }
            });
            for (std::size_t i = quads * 4; i < n; ++i) {
                dst[i] = signed_float ? -src[i] : (1.0f - src[i]);
            }
#else
            slimcv::invert_into(src, dst, n, 1, signed_float);
#endif
            return 0;
        }
        case WasmDType::Float64: {
            const auto* src = static_cast<const double*>(src_ptr);
            auto* dst = static_cast<double*>(dst_ptr);
#ifdef __wasm_simd128__
            const std::size_t pairs = n / 2;
            slimcv::detail::partition(pairs, threads, [&](std::size_t beg, std::size_t end, std::size_t) {
                const v128_t one = wasm_f64x2_splat(1.0);
                for (std::size_t p = beg; p < end; ++p) {
                    const std::size_t i = p * 2;
                    const v128_t v = wasm_v128_load(src + i);
                    wasm_v128_store(dst + i, signed_float ? wasm_f64x2_neg(v) : wasm_f64x2_sub(one, v));
                }
            });
            if (n & 1) {
                const std::size_t i = n - 1;
                dst[i] = signed_float ? -src[i] : (1.0 - src[i]);
            }
#else
            slimcv::invert_into(src, dst, n, 1, signed_float);
#endif
            return 0;
        }
        default:
            return -1;
    }
}
} // namespace

WasmArray util_invert(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js, bool signed_float) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    WasmArray out(view.dtype, view.shape);
    if (invert_buffer_impl(view.ptr, out.bytes.data(), view.n, view.dtype, signed_float) != 0) {
        throw std::invalid_argument("Unsupported dtype for invert");
    }
    return out;
}

WasmArray util_compare_images(std::uintptr_t ptr0, int dt0, const std::vector<double>& sh0,
                              std::uintptr_t ptr1, int dt1, const std::vector<double>& sh1,
                              int method, const std::vector<double>& grid_js) {
    auto v0 = WasmInputView::from_wasm_heap(ptr0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(ptr1, dt1, sh1);
    if (v0.shape != v1.shape) {
        throw std::invalid_argument("Images must have the same shape.");
    }
    if (method < 0 || method > 2) {
        throw std::invalid_argument("Wrong value for `method`. Must be either \"diff\", \"blend\" or \"checkerboard\".");
    }
    if (method == 2 && v0.shape.size() != 2) {
        throw std::invalid_argument("Images must be 2-dimensional to be compared with the checkerboard method.");
    }

    std::vector<double> f0_buf, f1_buf;
    const void* p0 = v0.ptr;
    const void* p1 = v1.ptr;
    PixelType pt0 = to_pixel_type(v0.dtype);
    PixelType pt1 = to_pixel_type(v1.dtype);

    if (pt0 != PixelType::float32 && pt0 != PixelType::float64) {
        f0_buf.resize(v0.n);
        if (v0.n > 0) {
            slimcv::convert_into(v0.ptr, f0_buf.data(), v0.n, pt0, PixelType::float64);
        }
        p0 = f0_buf.data();
        pt0 = PixelType::float64;
    }
    if (pt1 != PixelType::float32 && pt1 != PixelType::float64) {
        f1_buf.resize(v1.n);
        if (v1.n > 0) {
            slimcv::convert_into(v1.ptr, f1_buf.data(), v1.n, pt1, PixelType::float64);
        }
        p1 = f1_buf.data();
        pt1 = PixelType::float64;
    }

    const PixelType out_pt = (method == 2)
        ? pt0
        : ((pt0 == PixelType::float64 || pt1 == PixelType::float64) ? PixelType::float64 : PixelType::float32);
    const WasmDType out_dt = from_pixel_type(out_pt);
    WasmArray out(out_dt, v0.shape);
    if (v0.n == 0) {
        return out;
    }

    detail::CompareGrid grid{};
    if (method == 2) {
        if (grid_js.size() < 6) {
            throw std::invalid_argument("Invalid checkerboard tile grid");
        }
        grid.rows = static_cast<std::size_t>(grid_js[0]);
        grid.columns = static_cast<std::size_t>(grid_js[1]);
        grid.row_step = static_cast<std::size_t>(grid_js[2]);
        grid.column_step = static_cast<std::size_t>(grid_js[3]);
        grid.row_tiles = static_cast<std::size_t>(grid_js[4]);
        grid.column_tiles = static_cast<std::size_t>(grid_js[5]);
    }

    const detail::CompareInput in0{p0, pt0};
    const detail::CompareInput in1{p1, pt1};
    const bool accepted = detail::compare_images_into(
        in0, in1, out.bytes.data(), v0.n,
        static_cast<detail::CompareMethod>(method), grid, slimcv::get_num_threads());

    if (!accepted) {
        if (method == 2) {
            compare_fallback_checkerboard(
                p0, pt0, p1, pt1, out.bytes.data(),
                grid.rows, grid.columns, grid.row_step, grid.column_step,
                grid.row_tiles, grid.column_tiles);
        } else if (out_pt == PixelType::float32) {
            compare_fallback_elemwise(
                static_cast<const float*>(p0), static_cast<const float*>(p1),
                out.mut_ptr<float>(), v0.n, method);
        } else {
            if (pt0 == PixelType::float32 && pt1 == PixelType::float32) {
                compare_fallback_elemwise(static_cast<const float*>(p0), static_cast<const float*>(p1), out.mut_ptr<double>(), v0.n, method);
            } else if (pt0 == PixelType::float32 && pt1 == PixelType::float64) {
                compare_fallback_elemwise(static_cast<const float*>(p0), static_cast<const double*>(p1), out.mut_ptr<double>(), v0.n, method);
            } else if (pt0 == PixelType::float64 && pt1 == PixelType::float32) {
                compare_fallback_elemwise(static_cast<const double*>(p0), static_cast<const float*>(p1), out.mut_ptr<double>(), v0.n, method);
            } else {
                compare_fallback_elemwise(static_cast<const double*>(p0), static_cast<const double*>(p1), out.mut_ptr<double>(), v0.n, method);
            }
        }
    }
    return out;
}

WasmArray util_crop(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                    const std::vector<double>& crop_pairs_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    const std::size_t ndim = view.shape.size();
    if (crop_pairs_js.size() != 2 * ndim) {
        throw std::invalid_argument("crop_width length mismatch");
    }
    if (ndim == 2) {
        const auto h = static_cast<std::ptrdiff_t>(view.shape[0]);
        const auto w = static_cast<std::ptrdiff_t>(view.shape[1]);
        const auto b0 = static_cast<std::ptrdiff_t>(crop_pairs_js[0]);
        const auto a0 = static_cast<std::ptrdiff_t>(crop_pairs_js[1]);
        const auto b1 = static_cast<std::ptrdiff_t>(crop_pairs_js[2]);
        const auto a1 = static_cast<std::ptrdiff_t>(crop_pairs_js[3]);
        if (b0 >= 0 && a0 >= 0 && b1 >= 0 && a1 >= 0 && b0 + a0 <= h && b1 + a1 <= w) {
            const std::size_t out_h = static_cast<std::size_t>(h - b0 - a0);
            const std::size_t out_w = static_cast<std::size_t>(w - b1 - a1);
            WasmArray out(view.dtype, {out_h, out_w});
            if (out_h > 0 && out_w > 0) {
                const std::size_t itemsize = dtype_size(view.dtype);
                const std::size_t in_row_bytes = static_cast<std::size_t>(w) * itemsize;
                const std::size_t out_row_bytes = out_w * itemsize;
                const auto* src = static_cast<const std::uint8_t*>(view.ptr) +
                                  static_cast<std::size_t>(b0) * in_row_bytes +
                                  static_cast<std::size_t>(b1) * itemsize;
                auto* dst = out.bytes.data();
                if (out_w == static_cast<std::size_t>(w)) {
                    std::memcpy(dst, src, out_h * out_row_bytes);
                } else {
                    for (std::size_t r = 0; r < out_h; ++r) {
                        std::memcpy(dst + r * out_row_bytes, src + r * in_row_bytes, out_row_bytes);
                    }
                }
            }
            return out;
        }
    }
    const CropView cv = make_crop_view(view);
    std::vector<CropSlice> slices(ndim);
    for (std::size_t i = 0; i < ndim; ++i) {
        const auto before = static_cast<std::ptrdiff_t>(crop_pairs_js[2 * i]);
        const auto after = static_cast<std::ptrdiff_t>(crop_pairs_js[2 * i + 1]);
        slices[i] = CropSlice{before, cv.shape[i] - after};
    }
    const CropPlan plan = slimcv::crop_view(cv, slices);
    std::vector<std::size_t> out_shape(ndim);
    for (std::size_t i = 0; i < ndim; ++i) {
        out_shape[i] = static_cast<std::size_t>(plan.view.shape[i]);
    }
    WasmArray out(view.dtype, out_shape);
    const auto out_strides = dense_byte_strides(out_shape, cv.itemsize);
    slimcv::crop_copy_into(cv, slices, out.bytes.data(), out_strides);
    return out;
}

WasmArray util_slice_along_axes(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                                const std::vector<double>& bounds_js, const std::vector<int>& axes_js,
                                bool has_axes) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (bounds_js.size() % 2 != 0) {
        throw std::invalid_argument("slice_along_axes bounds must be pairs");
    }
    const std::size_t k = bounds_js.size() / 2;
    std::vector<SliceAlongAxesPair> pairs(k);
    for (std::size_t i = 0; i < k; ++i) {
        pairs[i] = SliceAlongAxesPair{
            static_cast<std::ptrdiff_t>(bounds_js[2 * i]),
            static_cast<std::ptrdiff_t>(bounds_js[2 * i + 1])
        };
    }
    std::vector<std::ptrdiff_t> axes;
    if (has_axes) {
        axes.reserve(axes_js.size());
        for (int a : axes_js) {
            axes.push_back(static_cast<std::ptrdiff_t>(a));
        }
    }
    const CropView cv = make_crop_view(view);
    const auto res = slimcv::slice_along_axes(cv, pairs, has_axes ? &axes : nullptr, true);
    return materialize_crop_view(res.view(), view.dtype);
}

WasmArray util_view_as_blocks(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                              const std::vector<double>& block_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    std::vector<std::ptrdiff_t> block(block_js.size());
    for (std::size_t i = 0; i < block_js.size(); ++i) {
        block[i] = static_cast<std::ptrdiff_t>(block_js[i]);
    }
    const CropView cv = make_crop_view(view);
    const CropView blocked = slimcv::view_as_blocks(cv, block);
    return materialize_crop_view(blocked, view.dtype);
}

WasmArray util_view_as_windows(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                               const std::vector<double>& window_js, const std::vector<double>& step_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    std::vector<std::ptrdiff_t> window(window_js.size());
    std::vector<std::ptrdiff_t> step(step_js.size());
    for (std::size_t i = 0; i < window_js.size(); ++i) {
        window[i] = static_cast<std::ptrdiff_t>(window_js[i]);
    }
    for (std::size_t i = 0; i < step_js.size(); ++i) {
        step[i] = static_cast<std::ptrdiff_t>(step_js[i]);
    }
    const CropView cv = make_crop_view(view);
    const CropView windowed = slimcv::view_as_windows(cv, window, step);
    return materialize_crop_view(windowed, view.dtype);
}

WasmArray util_label_points(std::uintptr_t coords_ptr, int coords_dtype, const std::vector<double>& coords_shape_js,
                            const std::vector<double>& out_shape_js) {
    auto coords = WasmInputView::from_wasm_heap(coords_ptr, coords_dtype, coords_shape_js);
    if (coords.shape.size() != 2) {
        throw std::invalid_argument("coords must be a 2D array of shape (N, D)");
    }
    const auto out_shape = cast_shape(out_shape_js);
    const std::size_t ndim = out_shape.size();
    const std::size_t n_points = coords.shape[0];
    if (ndim == 0 || coords.shape[1] != ndim) {
        throw std::invalid_argument("Dimensionality of points should match the output shape");
    }
    if (ndim > 32) {
        throw std::invalid_argument("label_points supports up to 32 dimensions");
    }

    const auto fcoords = view_as_const<double>(coords);
    std::vector<std::vector<std::int64_t>> col_bufs(ndim, std::vector<std::int64_t>(n_points));
    for (std::size_t p = 0; p < n_points; ++p) {
        for (std::size_t d = 0; d < ndim; ++d) {
            const double val = fcoords[p * ndim + d];
            if (val < 0.0) {
                throw std::invalid_argument("Coordinates should be positive and start from 0");
            }
            col_bufs[d][p] = static_cast<std::int64_t>(std::nearbyint(val));
        }
    }

    std::vector<const std::int64_t*> axes(ndim);
    std::vector<std::ptrdiff_t> strides(ndim, static_cast<std::ptrdiff_t>(sizeof(std::int64_t)));
    for (std::size_t d = 0; d < ndim; ++d) {
        axes[d] = col_bufs[d].data();
    }

    WasmArray out(WasmDType::UInt64, out_shape);
    const std::size_t out_count = out.numel();
    const detail::LabelPointsInput input{
        axes.data(), strides.data(), out_shape.data(), ndim, n_points, out_count
    };
    const bool accepted = detail::label_points_into(input, out.mut_ptr<std::uint64_t>(), slimcv::get_num_threads());
    if (!accepted) {
        throw std::out_of_range("label_points coordinates out of bounds for output_shape");
    }
    return out;
}

WasmArray util_map_array(std::uintptr_t in_ptr, int in_dt_code, const std::vector<double>& in_sh_js,
                         std::uintptr_t keys_ptr, int keys_dt_code, const std::vector<double>& keys_sh_js,
                         std::uintptr_t vals_ptr, int vals_dt_code, const std::vector<double>& vals_sh_js) {
    auto v_in = WasmInputView::from_wasm_heap(in_ptr, in_dt_code, in_sh_js);
    auto v_keys = WasmInputView::from_wasm_heap(keys_ptr, keys_dt_code, keys_sh_js);
    auto v_vals = WasmInputView::from_wasm_heap(vals_ptr, vals_dt_code, vals_sh_js);

    if (v_keys.shape.size() != 1 || v_vals.shape.size() != 1 || v_vals.n < v_keys.n) {
        throw std::invalid_argument("map_array input_vals and output_vals must be 1D with len(output_vals) >= len(input_vals)");
    }

    // Cast keys to input_arr dtype semantics before building word lookup table.
    const unsigned bits = dtype_bits(v_in.dtype);
    std::vector<std::uint64_t> in_words = extract_words_by_dtype(v_in.ptr, v_in.n, v_in.dtype);
    std::vector<std::uint64_t> key_words;
    if (v_keys.dtype == v_in.dtype) {
        key_words = extract_words_by_dtype(v_keys.ptr, v_keys.n, v_keys.dtype);
    } else {
        const auto keys_i64 = view_as_const<std::int64_t>(v_keys);
        key_words.resize(v_keys.n);
        for (std::size_t i = 0; i < v_keys.n; ++i) {
            key_words[i] = static_cast<std::uint64_t>(keys_i64[i]);
        }
    }

    const std::size_t itemsize = dtype_size(v_vals.dtype);
    WasmArray out(v_vals.dtype, v_in.shape);
    if (v_in.n == 0) {
        return out;
    }

    const detail::MapArrayInput plan{
        in_words.data(), v_in.n,
        key_words.data(), v_vals.ptr, v_keys.n,
        itemsize, bits, static_cast<std::ptrdiff_t>(itemsize)
    };
    const detail::MapArrayOutput target{out.bytes.data(), static_cast<std::ptrdiff_t>(itemsize)};
    detail::map_array_into(plan, target, slimcv::get_num_threads());
    return out;
}

WasmArray util_montage(std::uintptr_t ptr, int dt_code, const std::vector<double>& sh_js,
                       std::uintptr_t fill_ptr, int fill_dt_code, const std::vector<double>& fill_sh_js,
                       std::size_t grid_rows, std::size_t grid_cols, std::size_t padding) {
    auto v = WasmInputView::from_wasm_heap(ptr, dt_code, sh_js);
    auto v_fill = WasmInputView::from_wasm_heap(fill_ptr, fill_dt_code, fill_sh_js);
    if (v.shape.size() != 4) {
        throw std::invalid_argument("montage normalized input must be 4D (N, H, W, C)");
    }
    if (v.dtype != v_fill.dtype) {
        throw std::invalid_argument("montage fill dtype must match array dtype");
    }
    const std::size_t n_images = v.shape[0];
    const std::size_t n_rows = v.shape[1];
    const std::size_t n_cols = v.shape[2];
    const std::size_t n_chan = v.shape[3];
    if (v_fill.n < n_chan || grid_rows == 0 || grid_cols == 0) {
        throw std::invalid_argument("Invalid montage grid or fill length");
    }
    if (n_images > 0 && (n_images - 1) / grid_cols >= grid_rows) {
        throw std::invalid_argument("montage grid_shape too small for number of images");
    }

    const std::size_t itemsize = dtype_size(v.dtype);
    const std::size_t out_h = (n_rows + padding) * grid_rows + padding;
    const std::size_t out_w = (n_cols + padding) * grid_cols + padding;

    const auto strides = dense_byte_strides(v.shape, itemsize);
    detail::MontageInput desc{};
    desc.data = v.ptr;
    desc.itemsize = itemsize;
    for (int i = 0; i < 4; ++i) {
        desc.shape[i] = v.shape[static_cast<std::size_t>(i)];
        desc.strides[i] = strides[static_cast<std::size_t>(i)];
    }

    WasmArray out(v.dtype, {out_h, out_w, n_chan});
    detail::montage_into(
        desc,
        detail::MontageGrid{grid_rows, grid_cols, padding},
        v_fill.ptr,
        detail::MontageOutput{out.bytes.data(), out_h, out_w},
        slimcv::get_num_threads());
    return out;
}

WasmArray util_random_noise_normal(std::uintptr_t img_ptr, const std::vector<double>& sh_js,
                                   std::uintptr_t noise_ptr, bool speckle) {
    auto v_img = WasmInputView::from_wasm_heap(img_ptr, static_cast<int>(WasmDType::Float64), sh_js);
    auto v_noise = WasmInputView::from_wasm_heap(noise_ptr, static_cast<int>(WasmDType::Float64), sh_js);
    WasmArray out(WasmDType::Float64, v_img.shape);
    const std::size_t total = v_img.n;
    if (total == 0) {
        return out;
    }
    const auto* src = v_img.as_typed<double>();
    const auto* ns = v_noise.as_typed<double>();
    auto* dst = out.mut_ptr<double>();
    constexpr std::size_t kChunk = 524288;
    for (std::size_t off = 0; off < total; off += kChunk) {
        const std::size_t count = std::min(kChunk, total - off);
        slimcv::random_noise_normal_into(src + off, ns + off, dst + off, count, speckle);
    }
    return out;
}

WasmArray util_random_noise_impulse(std::uintptr_t img_ptr, const std::vector<double>& sh_js,
                                    std::uintptr_t flipped_ptr, double p,
                                    std::uintptr_t salted_ptr, double q, double low) {
    auto v_img = WasmInputView::from_wasm_heap(img_ptr, static_cast<int>(WasmDType::Float64), sh_js);
    WasmArray out(WasmDType::Float64, v_img.shape);
    const std::size_t total = v_img.n;
    if (total == 0) {
        return out;
    }
    const auto* src = v_img.as_typed<double>();
    const auto* flp = reinterpret_cast<const double*>(flipped_ptr);
    const auto* slt = reinterpret_cast<const double*>(salted_ptr);
    auto* dst = out.mut_ptr<double>();
    const bool p_endpoint = (p == 0.0 || p == 1.0 || flp == nullptr);
    const bool q_endpoint = (q == 0.0 || q == 1.0 || slt == nullptr);
    constexpr std::size_t kChunk = 524288;
    for (std::size_t off = 0; off < total; off += kChunk) {
        const std::size_t count = std::min(kChunk, total - off);
        const RandomNoiseDraw flip_draw{p_endpoint ? nullptr : flp + off, p_endpoint ? 0 : count, p};
        const RandomNoiseDraw salt_draw{q_endpoint ? nullptr : slt + off, q_endpoint ? 0 : count, q};
        slimcv::random_noise_impulse_into(src + off, dst + off, count, flip_draw, salt_draw, low);
    }
    return out;
}

std::vector<double> util_regular_grid(const std::vector<double>& ar_shape_js, double n_points) {
    const std::size_t ndim = ar_shape_js.size();
    std::vector<std::int64_t> dims(ndim);
    for (std::size_t i = 0; i < ndim; ++i) {
        dims[i] = static_cast<std::int64_t>(ar_shape_js[i]);
    }
    ComponentsView cv{};
    cv.data = dims.empty() ? nullptr : dims.data();
    cv.type = PixelType::int64;
    cv.shape = {ndim};
    cv.strides = {static_cast<std::ptrdiff_t>(sizeof(std::int64_t))};
    const auto slices = slimcv::regular_grid(cv, n_points, sizeof(std::ptrdiff_t));
    std::vector<double> out;
    out.reserve(slices.size() * 3);
    for (const auto& s : slices) {
        out.push_back(s.kind == RegularGridSliceKind::strided ? 1.0 : 0.0);
        out.push_back(static_cast<double>(s.start));
        out.push_back(static_cast<double>(s.step));
    }
    return out;
}

WasmArray util_regular_seeds(const std::vector<double>& ar_shape_js, double n_points, int out_dtype_code) {
    const auto out_shape = cast_shape(ar_shape_js);
    const std::size_t ndim = out_shape.size();
    std::vector<std::int64_t> dims(ndim);
    for (std::size_t i = 0; i < ndim; ++i) {
        dims[i] = static_cast<std::int64_t>(out_shape[i]);
    }
    ComponentsView cv{};
    cv.data = dims.empty() ? nullptr : dims.data();
    cv.type = PixelType::int64;
    cv.shape = {ndim};
    cv.strides = {static_cast<std::ptrdiff_t>(sizeof(std::int64_t))};
    const auto slices = slimcv::regular_grid(cv, n_points, sizeof(std::ptrdiff_t));

    const WasmDType out_dt = static_cast<WasmDType>(out_dtype_code);
    const detail::RegularSeedsType seeds_dt = to_seeds_type(out_dt);
    WasmArray out(out_dt, out_shape);
    const std::size_t output_count = out.numel();

    std::vector<detail::RegularSeedsAxis> axes(ndim);
    bool empty = false;
    std::size_t elem_stride = 1;
    std::size_t selected = 1;
    for (std::size_t d = ndim; d-- > 0;) {
        const std::size_t dim_len = out_shape[d];
        std::size_t start = 0;
        std::size_t step = 1;
        if (slices[d].kind == RegularGridSliceKind::strided) {
            start = static_cast<std::size_t>(slices[d].start);
            step = static_cast<std::size_t>(slices[d].step);
        }
        std::size_t count = 0;
        if (start < dim_len) {
            count = (dim_len - start - 1) / step + 1;
        }
        axes[d] = detail::RegularSeedsAxis{start, step, count, elem_stride};
        elem_stride *= dim_len;
        if (count == 0) {
            empty = true;
        } else {
            selected *= count;
        }
    }
    if (empty) {
        selected = 0;
    }

    const detail::RegularSeedsGrid grid{
        axes.empty() ? nullptr : axes.data(),
        ndim,
        selected,
        output_count
    };
    detail::regular_seeds_assign(grid, out.bytes.data(), seeds_dt, slimcv::get_num_threads());
    return out;
}

WasmArray util_unique_rows(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("unique_rows() only makes sense for 2D arrays");
    }
    const std::size_t rows = view.shape[0];
    const std::size_t cols = view.shape[1];
    const std::size_t itemsize = dtype_size(view.dtype);
    const std::size_t row_bytes = cols * itemsize;
    if (rows == 0 || row_bytes == 0) {
        return WasmArray(view.dtype, {0, cols});
    }

    std::vector<std::int64_t> indices(rows);
    const detail::UniqueRowsInput input{
        static_cast<const unsigned char*>(view.ptr),
        rows,
        row_bytes
    };
    const std::size_t unique_count = detail::unique_rows_indices(
        input, indices.data(), slimcv::get_num_threads());

    WasmArray out(view.dtype, {unique_count, cols});
    const auto* src = static_cast<const unsigned char*>(view.ptr);
    auto* dst = out.bytes.data();
    for (std::size_t i = 0; i < unique_count; ++i) {
        const std::size_t src_row = static_cast<std::size_t>(indices[i]);
        std::memcpy(dst + i * row_bytes, src + src_row * row_bytes, row_bytes);
    }
    return out;
}

// Source and destination are contiguous, non-overlapping buffers.
void util_transpose_2d(
    std::uintptr_t src_ptr,
    std::uintptr_t dst_ptr,
    int dtype_code,
    std::size_t rows,
    std::size_t cols
) {
    const auto dt = static_cast<WasmDType>(dtype_code);
    if (static_cast<int>(dt) != dtype_code) {
        throw std::invalid_argument("util_transpose_2d received an invalid dtype");
    }
    const std::size_t element_bytes = dtype_size(dt);
    if (element_bytes == 0) {
        throw std::invalid_argument("util_transpose_2d received an invalid dtype");
    }
    if (rows == 0 || cols == 0) {
        return;
    }
    if (src_ptr == 0 || dst_ptr == 0) {
        throw std::invalid_argument("util_transpose_2d requires non-null buffers");
    }

    constexpr std::size_t max_size = static_cast<std::size_t>(-1);
    if (rows > max_size / element_bytes / cols) {
        throw std::overflow_error("util_transpose_2d byte length overflows size_t");
    }

    const auto* src = reinterpret_cast<const std::uint8_t*>(src_ptr);
    auto* dst = reinterpret_cast<std::uint8_t*>(dst_ptr);
    switch (element_bytes) {
        case 1:
            transpose_tiles<1>(src, dst, rows, cols);
            break;
        case 2:
            transpose_tiles<2>(src, dst, rows, cols);
            break;
        case 4:
            transpose_tiles<4>(src, dst, rows, cols);
            break;
        case 8:
            transpose_tiles<8>(src, dst, rows, cols);
            break;
        case 16:
            transpose_tiles<16>(src, dst, rows, cols);
            break;
        default:
            throw std::invalid_argument("util_transpose_2d received an unsupported dtype size");
    }
}

} // namespace slimcv::wasm::util

namespace slimcv::wasm::capi_detail {

int invert_buffer(const void* src, void* dst, std::size_t n, WasmDType dt, bool signed_float) {
    return slimcv::wasm::util::invert_buffer_impl(src, dst, n, dt, signed_float);
}

int transpose_2d_raw(std::uintptr_t src_ptr, std::uintptr_t dst_ptr, WasmDType dt, std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0) return 0;
    const std::size_t element_bytes = dtype_size(dt);
    constexpr std::size_t max_size = static_cast<std::size_t>(-1);
    if (element_bytes == 0 || rows > max_size / element_bytes / cols) {
        return -1;
    }
    const auto* src = reinterpret_cast<const std::uint8_t*>(src_ptr);
    auto* dst = reinterpret_cast<std::uint8_t*>(dst_ptr);
    switch (element_bytes) {
        case 1: slimcv::wasm::util::transpose_tiles<1>(src, dst, rows, cols); return 0;
        case 2: slimcv::wasm::util::transpose_tiles<2>(src, dst, rows, cols); return 0;
        case 4: slimcv::wasm::util::transpose_tiles<4>(src, dst, rows, cols); return 0;
        case 8: slimcv::wasm::util::transpose_tiles<8>(src, dst, rows, cols); return 0;
        case 16: slimcv::wasm::util::transpose_tiles<16>(src, dst, rows, cols); return 0;
        default: return -1;
    }
}

} // namespace slimcv::wasm::capi_detail

EMSCRIPTEN_BINDINGS(slimcv_util) {
    using namespace emscripten;
    using namespace slimcv::wasm::util;

    function("util_convert", &util_convert);
    function("util_invert", &util_invert);
    function("util_transpose_2d", &util_transpose_2d);
    function("util_compare_images", &util_compare_images);
    function("util_crop", &util_crop);
    function("util_slice_along_axes", &util_slice_along_axes);
    function("util_view_as_blocks", &util_view_as_blocks);
    function("util_view_as_windows", &util_view_as_windows);
    function("util_label_points", &util_label_points);
    function("util_map_array", &util_map_array);
    function("util_montage", &util_montage);
    function("util_random_noise_normal", &util_random_noise_normal);
    function("util_random_noise_impulse", &util_random_noise_impulse);
    function("util_regular_grid", &util_regular_grid);
    function("util_regular_seeds", &util_regular_seeds);
    function("util_unique_rows", &util_unique_rows);
}
