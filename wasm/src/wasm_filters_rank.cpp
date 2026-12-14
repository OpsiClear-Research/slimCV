#include "wasm_ndarray.hpp"
#include "wasm_execution.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/rank.hpp"
#include <emscripten/bind.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv::wasm::filters_rank {

namespace {

template <typename T>
void fill_positive_real(const void* src, std::uint8_t* dst, std::size_t n) {
    const auto* p = static_cast<const T*>(src);
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = (p[i] > T(0)) ? std::uint8_t{255} : std::uint8_t{0};
    }
}

std::vector<std::uint8_t> footprint_to_u8(const WasmInputView& fp) {
    std::vector<std::uint8_t> out(fp.n, 0);
    if (fp.n == 0) {
        return out;
    }
    switch (fp.dtype) {
        case WasmDType::Bool:
        case WasmDType::UInt8:
            fill_positive_real<std::uint8_t>(fp.ptr, out.data(), fp.n);
            break;
        case WasmDType::Int8:
            fill_positive_real<std::int8_t>(fp.ptr, out.data(), fp.n);
            break;
        case WasmDType::UInt16:
            fill_positive_real<std::uint16_t>(fp.ptr, out.data(), fp.n);
            break;
        case WasmDType::Int16:
            fill_positive_real<std::int16_t>(fp.ptr, out.data(), fp.n);
            break;
        case WasmDType::UInt32:
            fill_positive_real<std::uint32_t>(fp.ptr, out.data(), fp.n);
            break;
        case WasmDType::Int32:
            fill_positive_real<std::int32_t>(fp.ptr, out.data(), fp.n);
            break;
        case WasmDType::UInt64:
            fill_positive_real<std::uint64_t>(fp.ptr, out.data(), fp.n);
            break;
        case WasmDType::Int64:
            fill_positive_real<std::int64_t>(fp.ptr, out.data(), fp.n);
            break;
        case WasmDType::Float32: {
            const auto* p = static_cast<const float*>(fp.ptr);
            for (std::size_t i = 0; i < fp.n; ++i) {
                out[i] = (!std::isnan(p[i]) && p[i] > 0.0f) ? std::uint8_t{255} : std::uint8_t{0};
            }
            break;
        }
        case WasmDType::Float64: {
            const auto* p = static_cast<const double*>(fp.ptr);
            for (std::size_t i = 0; i < fp.n; ++i) {
                out[i] = (!std::isnan(p[i]) && p[i] > 0.0) ? std::uint8_t{255} : std::uint8_t{0};
            }
            break;
        }
        case WasmDType::Complex64: {
            const auto* p = static_cast<const float*>(fp.ptr);
            for (std::size_t i = 0; i < fp.n; ++i) {
                const float re = p[2 * i];
                const float im = p[2 * i + 1];
                out[i] = (!std::isnan(re) && !std::isnan(im) && (re > 0.0f || (re == 0.0f && im > 0.0f)))
                             ? std::uint8_t{255}
                             : std::uint8_t{0};
            }
            break;
        }
        case WasmDType::Complex128: {
            const auto* p = static_cast<const double*>(fp.ptr);
            for (std::size_t i = 0; i < fp.n; ++i) {
                const double re = p[2 * i];
                const double im = p[2 * i + 1];
                out[i] = (!std::isnan(re) && !std::isnan(im) && (re > 0.0 || (re == 0.0 && im > 0.0)))
                             ? std::uint8_t{255}
                             : std::uint8_t{0};
            }
            break;
        }
    }
    return out;
}

bool valid_rank_output_dtype(WasmDType dt) {
    return dt == WasmDType::Bool || dt == WasmDType::UInt8 || dt == WasmDType::UInt16 ||
           dt == WasmDType::Float32 || dt == WasmDType::Float64;
}

inline std::uint8_t u8_border_median(const std::uint8_t* src, std::size_t h, std::size_t w,
                                     std::size_t r, std::size_t c, bool cross_only) {
    std::array<std::uint8_t, 9> vals{};
    std::size_t count = 0;
    const std::size_t r0 = (r > 0) ? (r - 1) : 0;
    const std::size_t r1 = (r + 1 < h) ? (r + 1) : (h - 1);
    const std::size_t c0 = (c > 0) ? (c - 1) : 0;
    const std::size_t c1 = (c + 1 < w) ? (c + 1) : (w - 1);
    for (std::size_t rr = r0; rr <= r1; ++rr) {
        const std::uint8_t* row = src + rr * w;
        for (std::size_t cc = c0; cc <= c1; ++cc) {
            if (cross_only && rr != r && cc != c) continue;
            vals[count++] = row[cc];
        }
    }
    const std::size_t k = count / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(k),
                     vals.begin() + static_cast<std::ptrdiff_t>(count));
    return vals[k];
}

void rank_median_3x3_u8(const std::uint8_t* src, std::uint8_t* dst,
                        std::size_t h, std::size_t w, bool cross_only) {
    const int workers = slimcv::detail::active_workers(h * w);
    slimcv::detail::partition(h, workers, [&](std::size_t y_begin, std::size_t y_end, std::size_t) {
        for (std::size_t r = y_begin; r < y_end; ++r) {
            std::uint8_t* out = dst + r * w;
            if (r == 0 || r + 1 == h) {
                for (std::size_t c = 0; c < w; ++c) {
                    out[c] = u8_border_median(src, h, w, r, c, cross_only);
                }
                continue;
            }
            const std::uint8_t* top = src + (r - 1) * w;
            const std::uint8_t* mid = src + r * w;
            const std::uint8_t* bot = src + (r + 1) * w;
            out[0] = u8_border_median(src, h, w, r, 0, cross_only);
            std::size_t c = 1;
#ifdef __wasm_simd128__
            if (cross_only) {
                for (; c + 16 <= w - 1; c += 16) {
                    v128_t a = wasm_v128_load(top + c);
                    v128_t b = wasm_v128_load(mid + c - 1);
                    v128_t d = wasm_v128_load(mid + c);
                    v128_t e = wasm_v128_load(mid + c + 1);
                    v128_t f = wasm_v128_load(bot + c);
                    v128_t lo1 = wasm_u8x16_min(a, b);
                    v128_t hi1 = wasm_u8x16_max(a, b);
                    v128_t lo2 = wasm_u8x16_min(d, e);
                    v128_t hi2 = wasm_u8x16_max(d, e);
                    v128_t m1 = wasm_u8x16_max(lo1, lo2);
                    v128_t m2 = wasm_u8x16_min(hi1, hi2);
                    v128_t t1 = wasm_u8x16_min(m1, m2);
                    v128_t t2 = wasm_u8x16_max(m1, m2);
                    v128_t med = wasm_u8x16_min(wasm_u8x16_max(t1, f), t2);
                    wasm_v128_store(out + c, med);
                }
            } else {
                auto cas = [](v128_t& a, v128_t& b) {
                    const v128_t lo = wasm_u8x16_min(a, b);
                    const v128_t hi = wasm_u8x16_max(a, b);
                    a = lo;
                    b = hi;
                };
                for (; c + 16 <= w - 1; c += 16) {
                    v128_t p0 = wasm_v128_load(top + c - 1);
                    v128_t p1 = wasm_v128_load(top + c);
                    v128_t p2 = wasm_v128_load(top + c + 1);
                    v128_t p3 = wasm_v128_load(mid + c - 1);
                    v128_t p4 = wasm_v128_load(mid + c);
                    v128_t p5 = wasm_v128_load(mid + c + 1);
                    v128_t p6 = wasm_v128_load(bot + c - 1);
                    v128_t p7 = wasm_v128_load(bot + c);
                    v128_t p8 = wasm_v128_load(bot + c + 1);
                    cas(p0, p1); cas(p3, p4); cas(p6, p7);
                    cas(p1, p2); cas(p4, p5); cas(p7, p8);
                    cas(p0, p1); cas(p3, p4); cas(p6, p7);
                    p3 = wasm_u8x16_max(p0, p3);
                    p6 = wasm_u8x16_max(p3, p6);
                    p5 = wasm_u8x16_min(p2, p5);
                    p2 = wasm_u8x16_min(p5, p8);
                    const v128_t t1 = wasm_u8x16_min(p1, p4);
                    const v128_t t2 = wasm_u8x16_max(p1, p4);
                    p4 = wasm_u8x16_min(wasm_u8x16_max(t1, p7), t2);
                    const v128_t u1 = wasm_u8x16_min(p6, p4);
                    const v128_t u2 = wasm_u8x16_max(p6, p4);
                    const v128_t med = wasm_u8x16_min(wasm_u8x16_max(u1, p2), u2);
                    wasm_v128_store(out + c, med);
                }
            }
#endif
            for (; c + 1 < w; ++c) {
                if (cross_only) {
                    std::uint8_t a = top[c], b = mid[c - 1], d = mid[c], e = mid[c + 1], f = bot[c];
                    if (a > b) std::swap(a, b);
                    if (d > e) std::swap(d, e);
                    a = std::max(a, d);
                    e = std::min(b, e);
                    std::uint8_t t1 = std::min(a, e), t2 = std::max(a, e);
                    out[c] = std::min(std::max(t1, f), t2);
                } else {
                    std::uint8_t p0 = top[c - 1], p1 = top[c], p2 = top[c + 1];
                    std::uint8_t p3 = mid[c - 1], p4 = mid[c], p5 = mid[c + 1];
                    std::uint8_t p6 = bot[c - 1], p7 = bot[c], p8 = bot[c + 1];
                    auto cas = [](std::uint8_t& x, std::uint8_t& y) {
                        if (x > y) std::swap(x, y);
                    };
                    cas(p0, p1); cas(p3, p4); cas(p6, p7);
                    cas(p1, p2); cas(p4, p5); cas(p7, p8);
                    cas(p0, p1); cas(p3, p4); cas(p6, p7);
                    p3 = std::max(p0, p3); p6 = std::max(p3, p6);
                    p5 = std::min(p2, p5); p2 = std::min(p5, p8);
                    std::uint8_t t1 = std::min(p1, p4), t2 = std::max(p1, p4);
                    p4 = std::min(std::max(t1, p7), t2);
                    std::uint8_t u1 = std::min(p6, p4), u2 = std::max(p6, p4);
                    out[c] = std::min(std::max(u1, p2), u2);
                }
            }
            out[w - 1] = u8_border_median(src, h, w, r, w - 1, cross_only);
        }
    });
}

#ifdef __wasm_simd128__
inline v128_t prefix_sum_u8x16(v128_t v) {
    const v128_t zero = wasm_i8x16_splat(0);
    v = wasm_i8x16_add(v, wasm_i8x16_shuffle(
        zero, v, 0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30));
    v = wasm_i8x16_add(v, wasm_i8x16_shuffle(
        zero, v, 0, 0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29));
    v = wasm_i8x16_add(v, wasm_i8x16_shuffle(
        zero, v, 0, 0, 0, 0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27));
    v = wasm_i8x16_add(v, wasm_i8x16_shuffle(
        zero, v, 0, 0, 0, 0, 0, 0, 0, 0, 16, 17, 18, 19, 20, 21, 22, 23));
    return v;
}
#endif

inline std::uint8_t median_from_u8x16_hist(const std::uint8_t* coarse,
                                          const std::uint8_t* fine,
                                          std::size_t pop) {
    if (pop == 0) return 0;

    // Each prefix is at most pop, which is at most 255.
    std::size_t k = pop / 2;
#ifdef __wasm_simd128__
    const v128_t coarse_prefix = prefix_sum_u8x16(wasm_v128_load(coarse));
    const auto group_mask = wasm_i8x16_bitmask(wasm_u8x16_gt(
        coarse_prefix, wasm_u8x16_splat(static_cast<std::uint8_t>(k))));
    const int g = __builtin_ctz(static_cast<unsigned>(group_mask));

    // An out-of-range swizzle index yields zero for the first group.
    const v128_t preceding = wasm_i8x16_swizzle(
        coarse_prefix, wasm_u8x16_splat(static_cast<std::uint8_t>(g - 1)));
    k -= wasm_u8x16_extract_lane(preceding, 0);

    const v128_t fine_prefix = prefix_sum_u8x16(wasm_v128_load(fine + (g << 4)));
    const auto bin_mask = wasm_i8x16_bitmask(wasm_u8x16_gt(
        fine_prefix, wasm_u8x16_splat(static_cast<std::uint8_t>(k))));
    const int b = __builtin_ctz(static_cast<unsigned>(bin_mask));
#else
    std::size_t g = 0;
    while (k >= coarse[g]) {
        k -= coarse[g];
        ++g;
    }

    const std::uint8_t* group = fine + (g << 4);
    std::size_t b = 0;
    while (k >= group[b]) {
        k -= group[b];
        ++b;
    }
#endif
    return static_cast<std::uint8_t>((g << 4) | b);
}

template <bool Add>
inline void update_rank_median_column(std::uint8_t* fine, std::uint8_t* coarse,
                                      const std::uint8_t* column_fine,
                                      const std::uint8_t* column_coarse) {
#ifdef __wasm_simd128__
    for (std::size_t bin = 0; bin < 256; bin += 16) {
        const v128_t hist = wasm_v128_load(fine + bin);
        const v128_t column = wasm_v128_load(column_fine + bin);
        if constexpr (Add) {
            wasm_v128_store(fine + bin, wasm_i8x16_add(hist, column));
        } else {
            wasm_v128_store(fine + bin, wasm_i8x16_sub(hist, column));
        }
    }
    const v128_t hist = wasm_v128_load(coarse);
    const v128_t column = wasm_v128_load(column_coarse);
    if constexpr (Add) {
        wasm_v128_store(coarse, wasm_i8x16_add(hist, column));
    } else {
        wasm_v128_store(coarse, wasm_i8x16_sub(hist, column));
    }
#else
    for (std::size_t bin = 0; bin < 256; ++bin) {
        if constexpr (Add) {
            fine[bin] += column_fine[bin];
        } else {
            fine[bin] -= column_fine[bin];
        }
    }
    for (std::size_t group = 0; group < 16; ++group) {
        if constexpr (Add) {
            coarse[group] += column_coarse[group];
        } else {
            coarse[group] -= column_coarse[group];
        }
    }
#endif
}

struct RankMedianRange {
    std::size_t begin;
    std::size_t end;
};

inline RankMedianRange rank_median_clipped_range(std::size_t position,
                                                std::size_t extent,
                                                std::size_t before,
                                                std::size_t after) {
    return {position - std::min(position, before),
            position + std::min(extent - position - 1, after) + 1};
}

void rank_median_rectangular_strip(const std::uint8_t* src, std::uint8_t* dst,
                                  std::size_t h, std::size_t w,
                                  std::size_t fh, std::size_t fw,
                                  std::size_t centre_r, std::size_t centre_c,
                                  std::size_t y_begin, std::size_t y_end) {
    if (y_begin == y_end) return;

    thread_local std::vector<std::uint8_t> col_fine;
    thread_local std::vector<std::uint8_t> col_coarse;
    col_fine.assign(w * 256, 0);
    col_coarse.assign(w * 16, 0);

    const auto update_row = [&](std::size_t rr, auto add) {
        const std::uint8_t* row = src + rr * w;
        for (std::size_t c = 0; c < w; ++c) {
            const std::uint8_t value = row[c];
            auto& bin = col_fine[c * 256 + value];
            auto& group = col_coarse[c * 16 + (value >> 4)];
            if constexpr (decltype(add)::value) {
                ++bin;
                ++group;
            } else {
                --bin;
                --group;
            }
        }
    };

    const std::size_t below = fh - centre_r - 1;
    const std::size_t right = fw - centre_c - 1;
    auto rows = rank_median_clipped_range(y_begin, h, centre_r, below);
    for (std::size_t rr = rows.begin; rr < rows.end; ++rr) {
        update_row(rr, std::true_type{});
    }

    for (std::size_t r = y_begin; r < y_end; ++r) {
        const auto next_rows = rank_median_clipped_range(r, h, centre_r, below);
        if (next_rows.begin != rows.begin) update_row(rows.begin, std::false_type{});
        if (next_rows.end != rows.end) update_row(rows.end, std::true_type{});
        rows = next_rows;

        alignas(16) std::array<std::uint8_t, 256> fine{};
        alignas(16) std::array<std::uint8_t, 16> coarse{};
        auto cols = rank_median_clipped_range(0, w, centre_c, right);
        for (std::size_t cc = cols.begin; cc < cols.end; ++cc) {
            update_rank_median_column<true>(fine.data(), coarse.data(),
                                           col_fine.data() + cc * 256,
                                           col_coarse.data() + cc * 16);
        }

        const std::size_t row_count = rows.end - rows.begin;
        std::uint8_t* out_row = dst + r * w;
        out_row[0] = median_from_u8x16_hist(coarse.data(), fine.data(),
                                           row_count * (cols.end - cols.begin));
        for (std::size_t c = 1; c < w; ++c) {
            const auto next_cols = rank_median_clipped_range(c, w, centre_c, right);
            if (next_cols.begin != cols.begin) {
                update_rank_median_column<false>(fine.data(), coarse.data(),
                                                 col_fine.data() + cols.begin * 256,
                                                 col_coarse.data() + cols.begin * 16);
            }
            if (next_cols.end != cols.end) {
                update_rank_median_column<true>(fine.data(), coarse.data(),
                                                col_fine.data() + cols.end * 256,
                                                col_coarse.data() + cols.end * 16);
            }
            cols = next_cols;
            out_row[c] = median_from_u8x16_hist(coarse.data(), fine.data(),
                                               row_count * (cols.end - cols.begin));
        }
    }
}

struct RankMedianRun {
    std::ptrdiff_t dr;
    std::ptrdiff_t dc;
    std::ptrdiff_t count;
};

struct RankMedianEndpoint {
    std::ptrdiff_t dr;
    std::ptrdiff_t dc;
};

struct RankMedianHistogram {
    alignas(16) std::array<std::uint8_t, 256> fine{};
    alignas(16) std::array<std::uint8_t, 16> coarse{};
    std::size_t pop = 0;

    template <bool Add>
    void update(std::uint8_t value) {
        if constexpr (Add) {
            ++fine[value];
            ++coarse[value >> 4];
            ++pop;
        } else {
            --fine[value];
            --coarse[value >> 4];
            --pop;
        }
    }

    std::uint8_t median() const {
        return median_from_u8x16_hist(coarse.data(), fine.data(), pop);
    }
};

template <bool Add, bool Clip>
inline void update_rank_median_endpoints(
    RankMedianHistogram& hist, const std::uint8_t* src, std::size_t stride,
    std::ptrdiff_t height, std::ptrdiff_t width, std::ptrdiff_t r, std::ptrdiff_t c,
    const std::vector<RankMedianEndpoint>& endpoints) {
    for (const auto& endpoint : endpoints) {
        if constexpr (Clip) {
            if (endpoint.dr < -r || endpoint.dr >= height - r ||
                endpoint.dc < -c || endpoint.dc >= width - c) {
                continue;
            }
        }
        const auto rr = static_cast<std::size_t>(r + endpoint.dr);
        const auto cc = static_cast<std::size_t>(c + endpoint.dc);
        hist.update<Add>(src[rr * stride + cc]);
    }
}

void rank_median_2d_u8_simd(const std::uint8_t* src, std::uint8_t* dst,
                           std::size_t h, std::size_t w, const std::uint8_t* fp,
                           std::size_t fh, std::size_t fw,
                           std::ptrdiff_t centre_r, std::ptrdiff_t centre_c,
                           std::size_t fp_active_count) {
    if (h == 0 || w == 0) return;

    const auto workers = slimcv::detail::active_workers(h * w);
    if (fp_active_count == fh * fw &&
        w <= std::vector<std::uint8_t>{}.max_size() / 256) {
        slimcv::detail::partition(h, workers,
            [&](std::size_t y_begin, std::size_t y_end, std::size_t) {
                rank_median_rectangular_strip(src, dst, h, w, fh, fw,
                                             static_cast<std::size_t>(centre_r),
                                             static_cast<std::size_t>(centre_c),
                                             y_begin, y_end);
            });
        return;
    }

    std::vector<RankMedianRun> initial;
    std::vector<RankMedianEndpoint> enter_east;
    std::vector<RankMedianEndpoint> leave_east;
    std::vector<RankMedianEndpoint> enter_south;
    std::vector<RankMedianEndpoint> leave_south;

    // Leaving endpoints are relative to the old centre. Entering endpoints
    // are relative to the new centre. A west step reverses the east lists.
    for (std::size_t fr = 0; fr < fh; ++fr) {
        const std::uint8_t* row = fp + fr * fw;
        const auto dr = static_cast<std::ptrdiff_t>(fr) - centre_r;
        for (std::size_t fc = 0; fc < fw;) {
            if (!row[fc]) {
                ++fc;
                continue;
            }
            const std::size_t start = fc;
            do {
                ++fc;
            } while (fc < fw && row[fc]);

            const auto dc = static_cast<std::ptrdiff_t>(start) - centre_c;
            const auto count = static_cast<std::ptrdiff_t>(fc - start);
            initial.push_back({dr, dc, count});
            leave_east.push_back({dr, dc});
            enter_east.push_back({dr, dc + count - 1});
        }
    }

    for (std::size_t fc = 0; fc < fw; ++fc) {
        const auto dc = static_cast<std::ptrdiff_t>(fc) - centre_c;
        for (std::size_t fr = 0; fr < fh;) {
            if (!fp[fr * fw + fc]) {
                ++fr;
                continue;
            }
            const std::size_t start = fr;
            do {
                ++fr;
            } while (fr < fh && fp[fr * fw + fc]);

            leave_south.push_back({static_cast<std::ptrdiff_t>(start) - centre_r, dc});
            enter_south.push_back({static_cast<std::ptrdiff_t>(fr - 1) - centre_r, dc});
        }
    }

    const auto height = static_cast<std::ptrdiff_t>(h);
    const auto width = static_cast<std::ptrdiff_t>(w);
    const auto top = centre_r;
    const auto bottom = height - (static_cast<std::ptrdiff_t>(fh - 1) - centre_r);
    const auto left = centre_c;
    const auto right = width - (static_cast<std::ptrdiff_t>(fw - 1) - centre_c);

    slimcv::detail::partition(h, workers,
        [&](std::size_t y_begin, std::size_t y_end, std::size_t) {
            if (y_begin == y_end) return;

            RankMedianHistogram hist;
            const auto first_r = static_cast<std::ptrdiff_t>(y_begin);
            for (const auto& run : initial) {
                if (run.dr < -first_r || run.dr >= height - first_r) continue;

                const auto rr = static_cast<std::size_t>(first_r + run.dr);
                const std::uint8_t* row = src + rr * w;
                const auto begin = std::max(run.dc, std::ptrdiff_t{0});
                const auto end = std::min(run.dc + run.count, width);
                for (auto cc = begin; cc < end; ++cc) {
                    hist.update<true>(row[cc]);
                }
            }

            std::ptrdiff_t c = 0;
            bool east = true;
            for (std::size_t y = y_begin; y < y_end; ++y) {
                const auto r = static_cast<std::ptrdiff_t>(y);
                std::uint8_t* out_row = dst + y * w;
                out_row[c] = hist.median();

                const std::ptrdiff_t step = east ? 1 : -1;
                const auto& leaving = east ? leave_east : enter_east;
                const auto& entering = east ? enter_east : leave_east;
                std::ptrdiff_t i = 1;
                const auto move_until = [&](std::ptrdiff_t end, auto clip) {
                    for (; i < end; ++i) {
                        update_rank_median_endpoints<false, decltype(clip)::value>(
                            hist, src, w, height, width, r, c, leaving);
                        c += step;
                        update_rank_median_endpoints<true, decltype(clip)::value>(
                            hist, src, w, height, width, r, c, entering);
                        out_row[c] = hist.median();
                    }
                };

                if (r >= top && r < bottom && left < right) {
                    // Step indices for which both centres are in [left, right).
                    const auto fast_begin = east ? left + 1 : width - right + 1;
                    const auto fast_end = east ? right : width - left;
                    move_until(fast_begin, std::true_type{});
                    move_until(fast_end, std::false_type{});
                }
                move_until(width, std::true_type{});

                if (y + 1 < y_end) {
                    update_rank_median_endpoints<false, true>(
                        hist, src, w, height, width, r, c, leave_south);
                    update_rank_median_endpoints<true, true>(
                        hist, src, w, height, width, r + 1, c, enter_south);
                    east = !east;
                }
            }
        });
}

} // namespace

WasmArray rank_apply(std::uintptr_t img_ptr, int img_dtype_code, const std::vector<double>& img_shape_js,
                     std::uintptr_t fp_ptr, int fp_dtype_code, const std::vector<double>& fp_shape_js,
                     bool has_mask, std::uintptr_t mask_ptr, int mask_dtype_code, const std::vector<double>& mask_shape_js,
                     int op_code, int out_dtype_code, int shift_x, int shift_y, int shift_z,
                     double p0, double p1, int s0, int s1, int n_bins) {
    if (op_code < 0 || op_code > 30) {
        throw std::invalid_argument("Invalid rank operation code");
    }

    const auto op = static_cast<slimcv::RankOperation>(op_code);
    const auto img = WasmInputView::from_wasm_heap(img_ptr, img_dtype_code, img_shape_js);
    const std::size_t ndim = img.shape.size();
    if (ndim < 1 || ndim > 4) {
        throw std::invalid_argument("`image` must have 1 to 4 dimensions, got " + std::to_string(ndim) + ".");
    }
    if (img.n == 0) {
        throw std::invalid_argument("The parameter `image` cannot be an empty array");
    }
    if (ndim == 2 && img.dtype == WasmDType::Bool) {
        throw std::invalid_argument("dtype cannot be bool.");
    }
    const bool use_nd = ndim == 1 || ndim == 4 || (ndim == 3 && op_code >= 16 && op_code <= 28);

    const auto fp = WasmInputView::from_wasm_heap(fp_ptr, fp_dtype_code, fp_shape_js);
    if (fp.shape.size() != ndim) {
        throw std::invalid_argument("Image dimensions and neighborhood dimensions do not match");
    }
    if (fp.n == 0) {
        throw std::invalid_argument("Footprint cannot be empty");
    }

    std::vector<std::uint8_t> img_u8_buf;
    const std::uint8_t* img_u8_ptr = nullptr;
    const std::uint16_t* img_u16_ptr = nullptr;
    bool is_u16 = false;
    std::size_t bins = 256;
    std::size_t out_depth = 1;

    if (img.dtype == WasmDType::UInt8) {
        img_u8_ptr = img.as_typed<std::uint8_t>();
    } else if (img.dtype == WasmDType::UInt16) {
        is_u16 = true;
        img_u16_ptr = img.as_typed<std::uint16_t>();
        const std::uint16_t max_u16 = slimcv::rank_max_u16(img_u16_ptr, img.n);
        const std::uint16_t capped = max_u16 > std::uint16_t{3} ? max_u16 : std::uint16_t{3};
        bins = static_cast<std::size_t>(capped) + 1;
        if (op == RankOperation::windowed_histogram && n_bins < 0) {
            out_depth = static_cast<std::size_t>(max_u16) + 1;
        }
    } else {
        img_u8_buf.resize(img.n);
        slimcv::convert_into(img.ptr, img_u8_buf.data(), img.n, to_pixel_type(img.dtype), PixelType::uint8);
        img_u8_ptr = img_u8_buf.data();
    }

    std::vector<std::uint8_t> fp_u8_buf;
    const std::uint8_t* fp_u8_ptr = nullptr;
    // Only the original 2D/3D kernels require a center-cleared footprint copy.
    const bool clear_center = !use_nd && op == RankOperation::noise_filter;
    if (!clear_center && (fp.dtype == WasmDType::Bool || fp.dtype == WasmDType::UInt8)) {
        fp_u8_ptr = fp.as_typed<std::uint8_t>();
    } else {
        fp_u8_buf = footprint_to_u8(fp);
        fp_u8_ptr = fp_u8_buf.data();
    }
    if (clear_center) {
        if (ndim == 2) {
            const std::ptrdiff_t r = static_cast<std::ptrdiff_t>(fp.shape[0] / 2) + shift_y;
            const std::ptrdiff_t c = static_cast<std::ptrdiff_t>(fp.shape[1] / 2) + shift_x;
            if (r < 0 || std::size_t(r) >= fp.shape[0] || c < 0 || std::size_t(c) >= fp.shape[1]) {
                throw std::out_of_range("Noise filter footprint center shift out of bounds");
            }
            fp_u8_buf[static_cast<std::size_t>(r) * fp.shape[1] + static_cast<std::size_t>(c)] = 0;
        } else {
            const std::ptrdiff_t p = static_cast<std::ptrdiff_t>(fp.shape[0] / 2) + shift_y;
            const std::ptrdiff_t r = static_cast<std::ptrdiff_t>(fp.shape[1] / 2) + shift_x;
            const std::ptrdiff_t c = static_cast<std::ptrdiff_t>(fp.shape[2] / 2) + shift_z;
            if (p < 0 || std::size_t(p) >= fp.shape[0] ||
                r < 0 || std::size_t(r) >= fp.shape[1] ||
                c < 0 || std::size_t(c) >= fp.shape[2]) {
                throw std::out_of_range("Noise filter footprint center shift out of bounds");
            }
            fp_u8_buf[(static_cast<std::size_t>(p) * fp.shape[1] + static_cast<std::size_t>(r)) * fp.shape[2] +
                      static_cast<std::size_t>(c)] = 0;
        }
    }

    std::vector<std::uint8_t> mask_u8_buf;
    const std::uint8_t* mask_u8_ptr = nullptr;
    if (has_mask) {
        const auto mask = WasmInputView::from_wasm_heap(mask_ptr, mask_dtype_code, mask_shape_js);
        if (mask.shape.size() != ndim) {
            throw std::invalid_argument("Mask rank must match image rank");
        }
        if (use_nd && mask.shape != img.shape) {
            throw std::invalid_argument("Mask shape must match image shape");
        }
        if (mask.n < img.n) {
            throw std::invalid_argument("rank mask storage is smaller than image");
        }
        if (mask.dtype == WasmDType::UInt8 || mask.dtype == WasmDType::Bool) {
            mask_u8_ptr = mask.as_typed<std::uint8_t>();
        } else {
            mask_u8_buf.resize(mask.n);
            slimcv::convert_into(mask.ptr, mask_u8_buf.data(), mask.n, to_pixel_type(mask.dtype), PixelType::uint8);
            mask_u8_ptr = mask_u8_buf.data();
        }
    }

    if (op == RankOperation::windowed_histogram) {
        if (n_bins >= 0) {
            if (n_bins == 0) {
                throw std::invalid_argument("rank output pixel depth must be positive");
            }
            out_depth = static_cast<std::size_t>(n_bins);
            if (use_nd && out_depth > bins) {
                throw std::invalid_argument("rank output depth exceeds histogram bins");
            }
        } else if (!is_u16) {
            out_depth = static_cast<std::size_t>(*std::max_element(img_u8_ptr, img_u8_ptr + img.n)) + 1;
        }
    }

    WasmDType out_dtype;
    if (out_dtype_code < 0) {
        if (op_code == 8 || op_code == 16) {
            out_dtype = WasmDType::Float64;
        } else {
            out_dtype = is_u16 ? WasmDType::UInt16 : WasmDType::UInt8;
        }
    } else {
        out_dtype = static_cast<WasmDType>(out_dtype_code);
    }
    if (!valid_rank_output_dtype(out_dtype)) {
        throw std::invalid_argument("Function call with ambiguous argument types");
    }

    std::vector<std::size_t> out_shape = img.shape;
    if (op_code == 16) {
        out_shape.push_back(out_depth);
    }
    const void* image = is_u16 ? static_cast<const void*>(img_u16_ptr) : static_cast<const void*>(img_u8_ptr);
    const std::size_t item_bytes = dtype_size(out_dtype);
    const std::size_t pixel_bytes = item_bytes * out_depth;
    if (use_nd) {
        const auto center = slimcv::rank_nd_center(fp.shape, op, shift_x, shift_y, shift_z);
        std::array<std::ptrdiff_t, 4> strides;
        std::size_t step = pixel_bytes;
        for (std::size_t axis = ndim; axis-- > 0;) {
            if (img.shape[axis] > std::numeric_limits<std::ptrdiff_t>::max() / step) {
                throw std::overflow_error("rank output byte size overflows ptrdiff_t");
            }
            strides[axis] = static_cast<std::ptrdiff_t>(step);
            step *= img.shape[axis];
        }
        WasmArray output(out_dtype, std::move(out_shape));
        slimcv::RankNDView view;
        view.image = image;
        view.mask = mask_u8_ptr;
        view.footprint = fp_u8_ptr;
        view.output = output.bytes.data();
        view.shape = img.shape;
        view.footprint_shape = fp.shape;
        view.center = {center.data(), ndim};
        view.output_strides = {strides.data(), ndim};
        view.output_type = to_pixel_type(out_dtype);
        view.bins = bins;
        view.uint16 = is_u16;
        view.output_depth = out_depth;
        slimcv::rank_nd_into(view, op, p0, p1, s0, s1);
        return output;
    }

    WasmArray output(out_dtype, std::move(out_shape));
    if (op_code == 6 && !is_u16 && out_dtype == WasmDType::UInt8 && ndim == 2) {
        const std::size_t fh = fp.shape[0];
        const std::size_t fw = fp.shape[1];
        const auto centre_r = static_cast<std::ptrdiff_t>(fh / 2) + shift_y;
        const auto centre_c = static_cast<std::ptrdiff_t>(fw / 2) + shift_x;
        if (centre_r < 0 || static_cast<std::size_t>(centre_r) >= fh) {
            throw std::invalid_argument("centre_r out of footprint bounds");
        }
        if (centre_c < 0 || static_cast<std::size_t>(centre_c) >= fw) {
            throw std::invalid_argument("centre_c out of footprint bounds");
        }

        bool mask_const_true = !has_mask;
        if (has_mask) {
            bool has_zero = false;
            bool has_nonzero = false;
            for (std::size_t i = 0; i < img.n; ++i) {
                if (mask_u8_ptr[i] == 0) {
                    has_zero = true;
                } else {
                    has_nonzero = true;
                }
                if (has_zero && has_nonzero) break;
            }
            if (!has_nonzero) {
                if (img.n != 0) {
                    std::memset(output.mut_ptr<std::uint8_t>(), 0, img.n);
                }
                return output;
            }
            mask_const_true = !has_zero;
        }

        if (mask_const_true) {
            const std::size_t h = img.shape[0];
            const std::size_t w = img.shape[1];
            if (fh == 3 && fw == 3 && shift_x == 0 && shift_y == 0 && h >= 3 && w >= 3) {
                const bool is_all_9 = fp_u8_ptr[0] && fp_u8_ptr[1] && fp_u8_ptr[2] &&
                                      fp_u8_ptr[3] && fp_u8_ptr[4] && fp_u8_ptr[5] &&
                                      fp_u8_ptr[6] && fp_u8_ptr[7] && fp_u8_ptr[8];
                const bool is_cross_5 = !fp_u8_ptr[0] && fp_u8_ptr[1] && !fp_u8_ptr[2] &&
                                        fp_u8_ptr[3] && fp_u8_ptr[4] && fp_u8_ptr[5] &&
                                        !fp_u8_ptr[6] && fp_u8_ptr[7] && !fp_u8_ptr[8];
                if (is_all_9 || is_cross_5) {
                    rank_median_3x3_u8(img_u8_ptr, output.mut_ptr<std::uint8_t>(),
                                       h, w, is_cross_5);
                    return output;
                }
            }

            std::size_t fp_active_count = 0;
            const std::size_t footprint_size = fh * fw;
            for (std::size_t i = 0; i < footprint_size; ++i) {
                fp_active_count += fp_u8_ptr[i] != 0;
            }
            if (fp_active_count == 0) {
                if (img.n != 0) {
                    std::memset(output.mut_ptr<std::uint8_t>(), 0, img.n);
                }
                return output;
            }
            if (fp_active_count <= 255) {
                rank_median_2d_u8_simd(img_u8_ptr, output.mut_ptr<std::uint8_t>(),
                                       h, w, fp_u8_ptr, fh, fw,
                                       centre_r, centre_c, fp_active_count);
                return output;
            }
        }
    }

    slimcv::RankView view;
    view.image = image;
    view.mask = mask_u8_ptr;
    view.footprint = fp_u8_ptr;
    view.output = output.bytes.data();
    view.output_type = to_pixel_type(out_dtype);
    view.bins = bins;
    view.uint16 = is_u16;
    view.serial_alias = false;

    if (ndim == 2) {
        view.shape = {1, img.shape[0], img.shape[1]};
        view.footprint_shape = {1, fp.shape[0], fp.shape[1]};
        view.center = {
            0,
            static_cast<std::ptrdiff_t>(fp.shape[0] / 2) + shift_y,
            static_cast<std::ptrdiff_t>(fp.shape[1] / 2) + shift_x,
        };
        view.output_strides = {
            0,
            static_cast<std::ptrdiff_t>(img.shape[1] * pixel_bytes),
            static_cast<std::ptrdiff_t>(pixel_bytes),
        };
        if (view.center[1] < 0 || static_cast<std::size_t>(view.center[1]) >= view.footprint_shape[1]) {
            throw std::invalid_argument("centre_r out of footprint bounds");
        }
        if (view.center[2] < 0 || static_cast<std::size_t>(view.center[2]) >= view.footprint_shape[2]) {
            throw std::invalid_argument("centre_c out of footprint bounds");
        }
    } else {
        view.shape = {img.shape[0], img.shape[1], img.shape[2]};
        view.footprint_shape = {fp.shape[0], fp.shape[1], fp.shape[2]};
        view.center = {
            static_cast<std::ptrdiff_t>(fp.shape[0] / 2) + shift_x,
            static_cast<std::ptrdiff_t>(fp.shape[1] / 2) + shift_y,
            static_cast<std::ptrdiff_t>(fp.shape[2] / 2) + shift_z,
        };
        view.output_strides = {
            static_cast<std::ptrdiff_t>(img.shape[1] * img.shape[2] * item_bytes),
            static_cast<std::ptrdiff_t>(img.shape[2] * item_bytes),
            static_cast<std::ptrdiff_t>(item_bytes),
        };
        for (int axis = 0; axis < 3; ++axis) {
            if (view.center[axis] < 0 || static_cast<std::size_t>(view.center[axis]) >= view.footprint_shape[axis]) {
                throw std::invalid_argument(std::string("half footprint + shift_") + static_cast<char>('x' + axis) +
                                            " must be between 0 and footprint");
            }
        }
    }

    if (op_code <= 12) {
        if (op_code >= 5 && op_code <= 8) {
            slimcv::rank_filter_into(view, op, slimcv::rank_aliases(view));
        } else {
            slimcv::rank_filter_into(view, op);
        }
    } else if (op_code <= 15) {
        slimcv::rank_statistics_into(view, op);
    } else if (op_code == 16) {
        slimcv::rank_windowed_histogram_into(view, out_depth);
    } else if (op_code <= 25) {
        slimcv::rank_percentile_into(view, op, p0, p1);
    } else if (op_code <= 28) {
        slimcv::rank_bilateral_into(view, op, static_cast<std::ptrdiff_t>(s0), static_cast<std::ptrdiff_t>(s1));
    } else {
        slimcv::rank_decisions_into(view, op);
    }

    return output;
}

} // namespace slimcv::wasm::filters_rank

EMSCRIPTEN_BINDINGS(slimcv_filters_rank) {
    using namespace emscripten;
    using namespace slimcv::wasm::filters_rank;

    function("rank_apply", &rank_apply);
}
