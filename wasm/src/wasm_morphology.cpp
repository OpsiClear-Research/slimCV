#include "wasm_capi_detail.hpp"
#include "wasm_ndarray.hpp"
#include "wasm_execution.hpp"
#include "slimcv/component_consumers.hpp"
#include "slimcv/components.hpp"
#include "slimcv/convex_hull_image.hpp"
#include "slimcv/convex_hull_object.hpp"
#include "slimcv/flood_fill.hpp"
#include "slimcv/footprint_decomposition.hpp"
#include "slimcv/footprint_dense.hpp"
#include "slimcv/footprint_shapes.hpp"
#include "slimcv/footprint_util.hpp"
#include "slimcv/h_extrema.hpp"
#include "slimcv/image.hpp"
#include "slimcv/isotropic_morphology.hpp"
#include "slimcv/local_extrema.hpp"
#include "slimcv/max_tree.hpp"
#include "slimcv/medial_axis.hpp"
#include "slimcv/morphology.hpp"
#include "slimcv/reconstruction.hpp"
#include "slimcv/remove_objects_by_distance.hpp"
#include "slimcv/skeletonize.hpp"
#include "slimcv/thin.hpp"
#include "max_tree_stages.hpp"
#include <emscripten/bind.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv::wasm::morphology {

using WasmIntP = std::conditional_t<sizeof(std::intptr_t) == 4, std::int32_t, std::int64_t>;
static_assert(sizeof(WasmIntP) == sizeof(std::intptr_t));

struct MorphologyLabelResult {
    WasmArray labels;
    double count = 0.0;
};

inline void make_zero_one_atoms(WasmDType dt, std::array<std::uint8_t, 16>& zero, std::array<std::uint8_t, 16>& one) {
    zero.fill(0);
    one.fill(0);
    switch (dt) {
        case WasmDType::Bool:
        case WasmDType::UInt8:
        case WasmDType::Int8:
            one[0] = 1;
            break;
        case WasmDType::UInt16:
        case WasmDType::Int16: {
            const std::uint16_t v = 1;
            std::memcpy(one.data(), &v, 2);
            break;
        }
        case WasmDType::UInt32:
        case WasmDType::Int32: {
            const std::uint32_t v = 1;
            std::memcpy(one.data(), &v, 4);
            break;
        }
        case WasmDType::UInt64:
        case WasmDType::Int64: {
            const std::uint64_t v = 1;
            std::memcpy(one.data(), &v, 8);
            break;
        }
        case WasmDType::Float32:
        case WasmDType::Complex64: {
            const float v = 1.0f;
            std::memcpy(one.data(), &v, 4);
            break;
        }
        case WasmDType::Float64:
        case WasmDType::Complex128: {
            const double v = 1.0;
            std::memcpy(one.data(), &v, 8);
            break;
        }
    }
}

inline std::vector<std::uint8_t> to_canonical_bool(const WasmInputView& view) {
    std::vector<std::uint8_t> out(view.n);
    if (view.n == 0) return out;
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        const auto* p = view.as_typed<std::uint8_t>();
        std::size_t i = 0;
#ifdef __wasm_simd128__
        const v128_t zero = wasm_i8x16_splat(0);
        const v128_t ones = wasm_i8x16_splat(1);
        for (; i + 16 <= view.n; i += 16) {
            const v128_t v = wasm_v128_load(p + i);
            const v128_t b = wasm_v128_and(wasm_i8x16_ne(v, zero), ones);
            wasm_v128_store(out.data() + i, b);
        }
#endif
        for (; i < view.n; ++i) out[i] = p[i] ? 1 : 0;
        return out;
    }
    if (view.dtype == WasmDType::Float32) {
        const auto* p = view.as_typed<float>();
        for (std::size_t i = 0; i < view.n; ++i) out[i] = p[i] != 0.0f ? 1 : 0;
        return out;
    }
    auto f64 = view_as_const<double>(view);
    for (std::size_t i = 0; i < view.n; ++i) out[i] = f64[i] != 0.0 ? 1 : 0;
    return out;
}

inline void binary_morph_step_2d(
    const std::uint8_t* src, std::uint8_t* dst,
    std::size_t h, std::size_t w,
    const std::vector<std::ptrdiff_t>& offsets,
    bool erode, int mode, bool mirror_fp) {
    if (h == 0 || w == 0) {
        return;
    }

    const std::uint8_t identity = erode ? 1 : 0;
    const std::uint8_t fill = mode == 5 ? 1 : mode == 6 ? 0 : identity;
    const std::uint64_t all_bits = ~std::uint64_t{0};
    const std::uint64_t fill_word = fill ? all_bits : 0;
    const std::uint64_t identity_word = erode ? all_bits : 0;
    const std::size_t tail_bits = w & 63;
    const std::size_t words_per_row = w / 64 + (tail_bits != 0);
    const std::size_t row_bytes = words_per_row * sizeof(std::uint64_t);
    const auto word_count = static_cast<std::ptrdiff_t>(words_per_row);

    struct Shift {
        std::ptrdiff_t dy;
        std::ptrdiff_t q;
        unsigned int r;
    };

    const std::ptrdiff_t sign = mirror_fp ? -1 : 1;
    std::vector<Shift> shifts;
    shifts.reserve(offsets.size() / 2);
    for (std::size_t k = 0; k < offsets.size() / 2; ++k) {
        const std::ptrdiff_t dx = offsets[2 * k + 1] * sign;
        std::ptrdiff_t q = dx / 64;
        std::ptrdiff_t r = dx % 64;
        if (r < 0) {
            --q;
            r += 64;
        }
        shifts.push_back({offsets[2 * k] * sign, q, static_cast<unsigned int>(r)});
    }

    if (h > static_cast<std::size_t>(-1) / row_bytes) {
        throw std::bad_alloc();
    }
    AlignedByteBuffer packed_buffer;
    packed_buffer.resize(h * row_bytes);
    auto* packed = packed_buffer.data();
    const int workers = slimcv::detail::active_workers(h * w);

    slimcv::detail::partition(h, workers, [&](std::size_t y_begin, std::size_t y_end, std::size_t) {
#ifdef __wasm_simd128__
        const v128_t zero = wasm_i8x16_splat(0);
#endif
        for (std::size_t y = y_begin; y < y_end; ++y) {
            const std::uint8_t* input = src + y * w;
            std::uint8_t* row = packed + y * row_bytes;
            for (std::size_t j = 0; j < words_per_row; ++j) {
                const std::size_t x = j * 64;
                const std::size_t count = std::min<std::size_t>(64, w - x);
                std::uint64_t word = 0;
                std::size_t bit = 0;
#ifdef __wasm_simd128__
                if (count == 64) {
                    const std::uint8_t* block = input + x;
                    const auto bits0 = static_cast<std::uint64_t>(static_cast<std::uint16_t>(
                        wasm_i8x16_bitmask(wasm_i8x16_ne(wasm_v128_load(block), zero))));
                    const auto bits1 = static_cast<std::uint64_t>(static_cast<std::uint16_t>(
                        wasm_i8x16_bitmask(wasm_i8x16_ne(wasm_v128_load(block + 16), zero))));
                    const auto bits2 = static_cast<std::uint64_t>(static_cast<std::uint16_t>(
                        wasm_i8x16_bitmask(wasm_i8x16_ne(wasm_v128_load(block + 32), zero))));
                    const auto bits3 = static_cast<std::uint64_t>(static_cast<std::uint16_t>(
                        wasm_i8x16_bitmask(wasm_i8x16_ne(wasm_v128_load(block + 48), zero))));
                    word = bits0 | (bits1 << 16) | (bits2 << 32) | (bits3 << 48);
                    bit = 64;
                }
#endif
                for (; bit < count; ++bit) {
                    word |= static_cast<std::uint64_t>(input[x + bit] != 0) << bit;
                }
                if (count < 64) {
                    word |= fill_word & (all_bits << tail_bits);
                }
                std::memcpy(row + j * sizeof(word), &word, sizeof(word));
            }
        }
    });

    const auto load_word = [](const std::uint8_t* row, std::ptrdiff_t index) {
        std::uint64_t word;
        std::memcpy(&word, row + static_cast<std::size_t>(index) * sizeof(word), sizeof(word));
        return word;
    };
    const auto get_word = [&](const std::uint8_t* row, std::ptrdiff_t index) {
        return index < 0 || index >= word_count ? fill_word : load_word(row, index);
    };

    struct RowShift {
        const std::uint8_t* row;
        std::ptrdiff_t q;
        unsigned int r;
    };

    const auto height = static_cast<std::ptrdiff_t>(h);
    slimcv::detail::partition(h, workers, [&](std::size_t y_begin, std::size_t y_end, std::size_t) {
        std::vector<RowShift> rows;
        rows.reserve(shifts.size());
#ifdef __wasm_simd128__
        const v128_t ones = wasm_i8x16_splat(1);
        const v128_t bit_masks = wasm_i8x16_make(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
#endif
        for (std::size_t y = y_begin; y < y_end; ++y) {
            std::uint8_t* out = dst + y * w;
            const auto signed_y = static_cast<std::ptrdiff_t>(y);
            std::ptrdiff_t first = 0;
            std::ptrdiff_t last = word_count;
            bool forced = false;
            rows.clear();

            for (const Shift& shift : shifts) {
                if (shift.dy < -signed_y || shift.dy >= height - signed_y) {
                    if (fill != identity) {
                        forced = true;
                        break;
                    }
                    continue;
                }

                const auto sy = static_cast<std::size_t>(signed_y + shift.dy);
                rows.push_back({packed + sy * row_bytes, shift.q, shift.r});
                first = std::max(first, -shift.q);
                last = std::min(last, word_count - shift.q - (shift.r != 0));
            }

            if (forced || rows.empty()) {
                std::memset(out, forced ? fill : identity, w);
                continue;
            }

            const auto write_word = [&](std::ptrdiff_t j, const auto& read_word) {
                std::uint64_t acc = identity_word;
                for (const RowShift& entry : rows) {
                    const std::ptrdiff_t index = j + entry.q;
                    std::uint64_t bits = read_word(entry.row, index) >> entry.r;
                    if (entry.r != 0) {
                        bits |= read_word(entry.row, index + 1) << (64 - entry.r);
                    }
                    acc = erode ? acc & bits : acc | bits;
                    if (acc == (erode ? 0 : all_bits)) {
                        break;
                    }
                }

                const std::size_t x = static_cast<std::size_t>(j) * 64;
                const std::size_t count = std::min<std::size_t>(64, w - x);
                std::size_t bit = 0;
#ifdef __wasm_simd128__
                for (; bit + 16 <= count; bit += 16) {
                    const v128_t lanes = wasm_u64x2_splat(acc >> bit);
                    const v128_t bytes = wasm_i8x16_shuffle(
                        lanes, lanes, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
                    const v128_t masked = wasm_v128_and(bytes, bit_masks);
                    wasm_v128_store(out + x + bit, wasm_u8x16_min(masked, ones));
                }
#endif
                for (; bit < count; ++bit) {
                    out[x + bit] = static_cast<std::uint8_t>((acc >> bit) & 1);
                }
            };

            if (first >= last) {
                for (std::ptrdiff_t j = 0; j < word_count; ++j) {
                    write_word(j, get_word);
                }
                continue;
            }
            for (std::ptrdiff_t j = 0; j < first; ++j) {
                write_word(j, get_word);
            }
            for (std::ptrdiff_t j = first; j < last; ++j) {
                write_word(j, load_word);
            }
            for (std::ptrdiff_t j = last; j < word_count; ++j) {
                write_word(j, get_word);
            }
        }
    });
}

inline std::vector<std::ptrdiff_t> c_strides_bytes(const std::vector<std::size_t>& shape, std::size_t itemsize) {
    std::vector<std::ptrdiff_t> s(shape.size(), static_cast<std::ptrdiff_t>(itemsize));
    for (std::size_t d = shape.size(); d > 1; --d) {
        s[d - 2] = s[d - 1] * static_cast<std::ptrdiff_t>(shape[d - 1]);
    }
    return s;
}

WasmArray morphology_footprint_dense(const std::vector<double>& shape_js, int dtype_code,
                                     int kind, const std::vector<double>& axis_costs, double limit) {
    const auto dt = static_cast<WasmDType>(dtype_code);
    const auto shape = cast_shape(shape_js);
    WasmArray out(dt, shape);
    std::array<std::uint8_t, 16> zero{}, one{};
    make_zero_one_atoms(dt, zero, one);
    slimcv::footprint_dense_into(
        out.bytes.data(), out.numel(), dtype_size(dt),
        zero.data(), one.data(),
        axis_costs.empty() ? nullptr : axis_costs.data(),
        axis_costs.size(),
        static_cast<slimcv::DenseFootprint>(kind),
        limit);
    return out;
}

std::vector<int> morphology_footprint_sphere_counts(int dimensions, double radius) {
    const auto counts = slimcv::footprint_sphere_counts(dimensions, static_cast<std::ptrdiff_t>(radius));
    return {static_cast<int>(counts[0]), static_cast<int>(counts[1]), static_cast<int>(counts[2])};
}

static std::vector<double> encode_footprint_crosses(const std::vector<slimcv::FootprintCross>& plans) {
    std::vector<double> out;
    out.reserve(plans.size() * 3);
    for (const auto& p : plans) {
        out.push_back(static_cast<double>(p.vertical));
        out.push_back(static_cast<double>(p.horizontal));
        out.push_back(static_cast<double>(p.repetitions));
    }
    return out;
}

std::vector<double> morphology_footprint_cross_costs(const std::vector<double>& costs, double limit) {
    const auto plans = slimcv::footprint_cross_costs(costs.data(), costs.size(), limit);
    return encode_footprint_crosses(plans);
}

std::vector<double> morphology_footprint_cross_sums(const std::vector<double>& sums_d, double height_d) {
    std::vector<std::ptrdiff_t> sums(sums_d.size());
    for (std::size_t i = 0; i < sums_d.size(); ++i) {
        sums[i] = static_cast<std::ptrdiff_t>(sums_d[i]);
    }
    const auto plans = slimcv::footprint_cross_sums(sums.data(), sums.size(), static_cast<std::size_t>(height_d));
    return encode_footprint_crosses(plans);
}

WasmArray morphology_footprint_element(int dtype_code, int kind, int dimensions, int axis, int direction,
                                       double vertical_d, double horizontal_d) {
    const auto dt = static_cast<WasmDType>(dtype_code);
    const std::size_t vertical = static_cast<std::size_t>(vertical_d);
    const std::size_t horizontal = static_cast<std::size_t>(horizontal_d);
    std::vector<std::size_t> shape;
    if (kind == 2) {
        shape = {2 * vertical + 1, 2 * horizontal + 1};
    } else {
        shape.assign(static_cast<std::size_t>(dimensions), 3);
    }
    WasmArray out(dt, shape);
    std::array<std::uint8_t, 16> zero{}, one{};
    make_zero_one_atoms(dt, zero, one);
    slimcv::footprint_element_into(
        out.bytes.data(), dtype_size(dt), zero.data(), one.data(),
        kind, dimensions, axis, direction, vertical, horizontal);
    return out;
}

WasmArray morphology_footprint_ellipse(double width_d, double height_d, int dtype_code) {
    if (width_d < 0 || height_d < 0) {
        throw std::invalid_argument("ellipse dimensions must be non-negative");
    }
    const std::size_t width = static_cast<std::size_t>(width_d);
    const std::size_t height = static_cast<std::size_t>(height_d);
    const std::size_t rows = 2 * height + 1;
    const std::size_t cols = 2 * width + 1;
    std::vector<std::uint8_t> mask(rows * cols, 0);
    slimcv::footprint_shapes_ellipse({mask.data(), mask.size()}, rows, cols, height_d, width_d);
    const auto dt = static_cast<WasmDType>(dtype_code);
    WasmArray out(dt, {rows, cols});
    std::array<std::uint8_t, 16> zero{}, one{};
    make_zero_one_atoms(dt, zero, one);
    slimcv::footprint_shapes_atoms(
        {mask.data(), mask.size()},
        {out.bytes.data(), out.bytes.size()},
        {zero.data(), dtype_size(dt)},
        {one.data(), dtype_size(dt)},
        rows * cols,
        dtype_size(dt));
    return out;
}

WasmArray morphology_footprint_hull(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("hull requires 2D input");
    }
    auto mask = to_canonical_bool(view);
    WasmArray out = WasmArray::create<bool>(view.shape);
    slimcv::footprint_shapes_hull(
        {mask.data(), mask.size()},
        {out.bytes.data(), out.bytes.size()},
        view.shape[0], view.shape[1]);
    return out;
}

WasmArray morphology_footprint_octahedron(double radius_d, int dtype_code, bool is_integer) {
    if (radius_d < 0) {
        throw std::invalid_argument("octahedron radius must be non-negative");
    }
    const auto dt = static_cast<WasmDType>(dtype_code);
    const std::size_t r_int = static_cast<std::size_t>(radius_d);
    const std::size_t n = 2 * r_int + 1;
    std::vector<std::uint8_t> mask(n * n * n, 0);
    if (is_integer && std::trunc(radius_d) == radius_d && n <= 512) {
        slimcv::footprint_shapes_octahedron({mask.data(), mask.size()}, r_int);
    } else {
        const std::size_t count = n * n * n;
        std::vector<double> x(count), y(count), z(count);
        const double step = n > 1 ? (2.0 * radius_d) / static_cast<double>(n - 1) : 0.0;
        for (std::size_t iz = 0; iz < n; ++iz) {
            const double zv = -radius_d + static_cast<double>(iz) * step;
            for (std::size_t iy = 0; iy < n; ++iy) {
                const double yv = -radius_d + static_cast<double>(iy) * step;
                for (std::size_t ix = 0; ix < n; ++ix) {
                    const double xv = -radius_d + static_cast<double>(ix) * step;
                    const std::size_t idx = (iz * n + iy) * n + ix;
                    z[idx] = zv;
                    y[idx] = yv;
                    x[idx] = xv;
                }
            }
        }
        slimcv::footprint_shapes_l1(
            {x.data(), count * sizeof(double)},
            {y.data(), count * sizeof(double)},
            {z.data(), count * sizeof(double)},
            {mask.data(), mask.size()},
            count, radius_d, true);
    }
    WasmArray out(dt, {n, n, n});
    std::array<std::uint8_t, 16> zero{}, one{};
    make_zero_one_atoms(dt, zero, one);
    slimcv::footprint_shapes_atoms(
        {mask.data(), mask.size()},
        {out.bytes.data(), out.bytes.size()},
        {zero.data(), dtype_size(dt)},
        {one.data(), dtype_size(dt)},
        n * n * n,
        dtype_size(dt));
    return out;
}

WasmArray morphology_footprint_pad(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js, bool pad_end) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.empty()) {
        throw std::invalid_argument("pad_footprint requires non-scalar footprint");
    }
    const std::size_t item = dtype_size(view.dtype);
    std::vector<std::size_t> out_shape(view.shape.size());
    std::vector<std::size_t> before(view.shape.size(), 0);
    for (std::size_t d = 0; d < view.shape.size(); ++d) {
        const bool even = (view.shape[d] % 2) == 0;
        before[d] = (even && !pad_end) ? 1 : 0;
        out_shape[d] = view.shape[d] + (even ? 1 : 0);
    }
    WasmArray out(view.dtype, out_shape);
    std::array<std::uint8_t, 16> zero{};
    zero.fill(0);
    slimcv::FootprintPadView pv;
    pv.input = view.ptr;
    pv.output = out.bytes.data();
    pv.zero = zero.data();
    pv.itemsize = item;
    pv.shape = view.shape;
    pv.before = before;
    pv.input_strides = c_strides_bytes(view.shape, item);
    pv.output_strides = c_strides_bytes(out_shape, item);
    pv.fortran = false;
    slimcv::footprint_pad_into(pv);
    return out;
}

WasmArray morphology_run(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    const std::vector<double>& flat_offsets, const std::vector<int>& fp_counts,
    const std::vector<double>& fp_iters, const std::vector<int>& fp_separable,
    int op, int mode, double cval, int out_dt_code) {
    auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const std::size_t ndim = view.shape.size();
    if (ndim == 0) {
        throw std::invalid_argument("morphology requires non-scalar image");
    }
    if (fp_counts.size() != fp_iters.size() || fp_counts.size() != fp_separable.size()) {
        throw std::invalid_argument("morphology footprint metadata length mismatch");
    }
    std::vector<slimcv::MorphologyFootprint> plans(fp_counts.size());
    std::size_t off_pos = 0;
    for (std::size_t k = 0; k < fp_counts.size(); ++k) {
        const std::size_t n_pts = static_cast<std::size_t>(fp_counts[k]);
        const std::size_t n_vals = n_pts * ndim;
        if (off_pos + n_vals > flat_offsets.size()) {
            throw std::invalid_argument("morphology footprint offsets out of bounds");
        }
        plans[k].offsets.resize(n_vals);
        for (std::size_t j = 0; j < n_vals; ++j) {
            plans[k].offsets[j] = static_cast<std::ptrdiff_t>(flat_offsets[off_pos + j]);
        }
        off_pos += n_vals;
        plans[k].iterations = static_cast<std::int64_t>(fp_iters[k]);
        plans[k].scipy_separable = fp_separable[k] != 0;
    }

    const auto out_dt = out_dt_code >= 0 ? static_cast<WasmDType>(out_dt_code)
                                         : (op >= 6 ? WasmDType::Bool : view.dtype);
    WasmArray out(out_dt, view.shape);
    if (ndim == 2 && op >= 6 && op <= 9 && plans.size() == 1 && plans[0].iterations == 1 &&
        !plans[0].offsets.empty() && plans[0].offsets.size() <= 512 &&
        (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) &&
        (out_dt == WasmDType::Bool || out_dt == WasmDType::UInt8) &&
        view.shape[0] >= 3 && view.shape[1] >= 3 && view.n > 0) {
        const std::size_t h = view.shape[0];
        const std::size_t w = view.shape[1];
        const auto* src = view.as_typed<std::uint8_t>();
        auto* dst = out.mut_ptr<std::uint8_t>();
        if (op == 6 || op == 7) {
            const bool erode = (op == 6);
            binary_morph_step_2d(src, dst, h, w, plans[0].offsets, erode, mode, !erode);
            return out;
        }
        AlignedByteBuffer tmp_buf;
        tmp_buf.resize(view.n);
        if (op == 8) {
            // binary_opening: erosion then dilation (erode=!mirror, dilate=mirror)
            binary_morph_step_2d(src, tmp_buf.data(), h, w, plans[0].offsets, true, mode, false);
            binary_morph_step_2d(tmp_buf.data(), dst, h, w, plans[0].offsets, false, mode, true);
        } else {
            // binary_closing: dilation then erosion
            binary_morph_step_2d(src, tmp_buf.data(), h, w, plans[0].offsets, false, mode, true);
            binary_morph_step_2d(tmp_buf.data(), dst, h, w, plans[0].offsets, true, mode, false);
        }
        return out;
    }
    const auto info = slimcv::morphology_into(
        view.ptr, out.bytes.data(),
        to_pixel_type(view.dtype), to_pixel_type(out_dt),
        view.shape, plans,
        static_cast<slimcv::MorphologyOp>(op),
        static_cast<slimcv::MorphologyMode>(mode),
        cval);
    if (info.unsupported_nan) {
        throw std::invalid_argument("morphology does not support NaN values in grayscale input/cval");
    }
    return out;
}

WasmArray morphology_isotropic(std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
                               double radius, const std::vector<double>& spacing, int op) {
    auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (view.shape.empty() || view.shape.size() > 3) {
        throw std::invalid_argument("isotropic morphology supports 1D to 3D images");
    }
    if (spacing.size() != view.shape.size()) {
        throw std::invalid_argument("spacing length must match image rank");
    }
    auto mask = to_canonical_bool(view);
    WasmArray out = WasmArray::create<bool>(view.shape);
    slimcv::isotropic_morphology_into(
        mask.data(), mask.size(),
        view.shape.size(), view.shape.data(),
        spacing.data(), radius,
        static_cast<slimcv::IsotropicOperation>(op),
        out.mut_ptr<std::uint8_t>(), out.numel());
    return out;
}

static slimcv::FloodGeometry build_flood_geometry(
    const WasmInputView& view, const std::vector<double>& seed_d,
    const std::vector<std::uint8_t>& fp_bool, const std::vector<std::size_t>& fp_shape) {
    const std::size_t ndim = view.shape.size();
    if (seed_d.size() != ndim) {
        throw std::invalid_argument("seed_point dimension mismatch");
    }
    slimcv::FloodGeometry g;
    g.shape.assign(view.shape.begin(), view.shape.end());
    g.strides = c_strides_bytes(view.shape, dtype_size(view.dtype));
    g.seed.resize(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        const auto s = static_cast<std::ptrdiff_t>(view.shape[d]);
        auto idx = static_cast<std::ptrdiff_t>(seed_d[d]) % s;
        if (idx < 0) idx += s;
        g.seed[d] = idx;
    }
    g.footprint_shape.assign(fp_shape.begin(), fp_shape.end());
    g.footprint = fp_bool;
    g.fortran = false;
    return g;
}

template <typename T>
static WasmArray flood_typed(const WasmInputView& view, const slimcv::FloodGeometry& g,
                             bool has_tol, double low_d, double high_d) {
    const T* src = view.as_typed<T>();
    const T low = has_tol ? static_cast<T>(low_d) : T{};
    const T high = has_tol ? static_cast<T>(high_d) : T{};
    const auto mask = slimcv::flood(src, g, has_tol, low, high);

    WasmArray out = WasmArray::create<bool>(view.shape);
    auto* dst = out.mut_ptr<std::uint8_t>();
    const std::size_t ndim = view.shape.size();
    std::vector<std::size_t> padded_shape(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        padded_shape[d] = static_cast<std::size_t>(mask.shape[d] + 2 * mask.padding[d]);
    }
    const auto padded_strides = slimcv::wasm::c_element_strides(padded_shape);
    const auto out_strides = slimcv::wasm::c_element_strides(view.shape);
    const std::size_t total = view.n;
    for (std::size_t i = 0; i < total; ++i) {
        std::size_t rem = i;
        std::size_t p_idx = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t coord = rem / out_strides[d];
            rem %= out_strides[d];
            p_idx += (coord + static_cast<std::size_t>(mask.padding[d])) * padded_strides[d];
        }
        dst[i] = mask.storage[p_idx] ? 1 : 0;
    }
    return out;
}

WasmArray morphology_flood(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    const std::vector<double>& seed_d,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    bool has_tol, double low_d, double high_d) {
    auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (view.n == 0) {
        return WasmArray::create<bool>(view.shape);
    }
    auto fpv = WasmInputView::from_wasm_heap(fp_ptr, fp_dt, fp_sh);
    auto fp_bool = to_canonical_bool(fpv);
    const auto g = build_flood_geometry(view, seed_d, fp_bool, fpv.shape);
    switch (view.dtype) {
        case WasmDType::Bool:
        case WasmDType::UInt8: return flood_typed<std::uint8_t>(view, g, has_tol, low_d, high_d);
        case WasmDType::Int8: return flood_typed<std::int8_t>(view, g, has_tol, low_d, high_d);
        case WasmDType::UInt16: return flood_typed<std::uint16_t>(view, g, has_tol, low_d, high_d);
        case WasmDType::Int16: return flood_typed<std::int16_t>(view, g, has_tol, low_d, high_d);
        case WasmDType::UInt32: return flood_typed<std::uint32_t>(view, g, has_tol, low_d, high_d);
        case WasmDType::Int32: return flood_typed<std::int32_t>(view, g, has_tol, low_d, high_d);
        case WasmDType::UInt64: return flood_typed<std::uint64_t>(view, g, has_tol, low_d, high_d);
        case WasmDType::Int64: return flood_typed<std::int64_t>(view, g, has_tol, low_d, high_d);
        case WasmDType::Float32: return flood_typed<float>(view, g, has_tol, low_d, high_d);
        case WasmDType::Float64: return flood_typed<double>(view, g, has_tol, low_d, high_d);
        default: throw std::invalid_argument("Unsupported dtype for flood");
    }
}

template <typename T>
static WasmArray flood_fill_typed(const WasmInputView& view, const slimcv::FloodGeometry& g,
                                  double new_val, bool has_tol, double low_d, double high_d) {
    const T* src = view.as_typed<T>();
    const T val = static_cast<T>(new_val);
    const T low = has_tol ? static_cast<T>(low_d) : T{};
    const T high = has_tol ? static_cast<T>(high_d) : T{};
    auto res = slimcv::flood_fill(src, g, val, has_tol, low, high);
    WasmArray out(view.dtype, view.shape);
    if (!res.empty()) {
        std::memcpy(out.bytes.data(), res.data(), res.size() * sizeof(T));
    }
    return out;
}

WasmArray morphology_flood_fill(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    const std::vector<double>& seed_d, double new_val,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    bool has_tol, double low_d, double high_d) {
    auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (view.n == 0) {
        return view.to_owned();
    }
    auto fpv = WasmInputView::from_wasm_heap(fp_ptr, fp_dt, fp_sh);
    auto fp_bool = to_canonical_bool(fpv);
    const auto g = build_flood_geometry(view, seed_d, fp_bool, fpv.shape);
    switch (view.dtype) {
        case WasmDType::Bool:
        case WasmDType::UInt8: return flood_fill_typed<std::uint8_t>(view, g, new_val, has_tol, low_d, high_d);
        case WasmDType::Int8: return flood_fill_typed<std::int8_t>(view, g, new_val, has_tol, low_d, high_d);
        case WasmDType::UInt16: return flood_fill_typed<std::uint16_t>(view, g, new_val, has_tol, low_d, high_d);
        case WasmDType::Int16: return flood_fill_typed<std::int16_t>(view, g, new_val, has_tol, low_d, high_d);
        case WasmDType::UInt32: return flood_fill_typed<std::uint32_t>(view, g, new_val, has_tol, low_d, high_d);
        case WasmDType::Int32: return flood_fill_typed<std::int32_t>(view, g, new_val, has_tol, low_d, high_d);
        case WasmDType::UInt64: return flood_fill_typed<std::uint64_t>(view, g, new_val, has_tol, low_d, high_d);
        case WasmDType::Int64: return flood_fill_typed<std::int64_t>(view, g, new_val, has_tol, low_d, high_d);
        case WasmDType::Float32: return flood_fill_typed<float>(view, g, new_val, has_tol, low_d, high_d);
        case WasmDType::Float64: return flood_fill_typed<double>(view, g, new_val, has_tol, low_d, high_d);
        default: throw std::invalid_argument("Unsupported dtype for flood_fill");
    }
}

static slimcv::ReconstructionType to_recon_type(WasmDType dt) {
    using T = slimcv::ReconstructionType;
    switch (dt) {
        case WasmDType::Bool: return T::boolean;
        case WasmDType::UInt8: return T::uint8;
        case WasmDType::Int8: return T::int8;
        case WasmDType::UInt16: return T::uint16;
        case WasmDType::Int16: return T::int16;
        case WasmDType::UInt32: return T::uint32;
        case WasmDType::Int32: return T::int32;
        case WasmDType::UInt64: return T::uint64;
        case WasmDType::Int64: return T::int64;
        case WasmDType::Float32: return T::float32;
        case WasmDType::Float64: return T::float64;
        default: throw std::invalid_argument("complex valued input is not supported");
    }
}

struct ReconViewHolder {
    std::vector<std::size_t> shape;
    std::vector<std::ptrdiff_t> strides;
    slimcv::ReconstructionView view;

    ReconViewHolder(const void* data, std::size_t bytes, WasmDType dt, std::vector<std::size_t> sh)
        : shape(std::move(sh)) {
        strides = c_strides_bytes(shape, dtype_size(dt));
        view.data = data;
        view.allocation = data;
        view.allocation_bytes = bytes;
        view.shape = {shape.data(), shape.size()};
        view.strides = {strides.data(), strides.size()};
        view.type = to_recon_type(dt);
        view.swapped = false;
    }
};

static WasmArray run_reconstruction_impl(
    const ReconViewHolder& seed_h, const ReconViewHolder& mask_h,
    std::vector<std::uint8_t> fp_bool, const std::vector<std::size_t>& fp_shape,
    const std::vector<std::size_t>& offset, slimcv::ReconstructionMethod method) {
    const std::size_t ndim = seed_h.shape.size();
    if (fp_shape.size() != ndim || offset.size() != ndim) {
        throw std::invalid_argument("Offset and footprint ndims must match image ndim");
    }
    std::size_t center_idx = 0;
    const auto fp_strides = slimcv::wasm::c_element_strides(fp_shape);
    for (std::size_t d = 0; d < ndim; ++d) {
        if (offset[d] >= fp_shape[d]) {
            throw std::invalid_argument("Offset must be included inside footprint");
        }
        center_idx += offset[d] * fp_strides[d];
    }
    if (!fp_bool.empty()) {
        fp_bool[center_idx] = 0;
    }
    if (!slimcv::reconstruction_ordered(seed_h.view, mask_h.view, method)) {
        throw std::invalid_argument(
            std::string("Intensity of seed image must be ") +
            (method == slimcv::ReconstructionMethod::dilation ? "less" : "greater") +
            " than that of the mask image for reconstruction by " +
            (method == slimcv::ReconstructionMethod::dilation ? "dilation." : "erosion."));
    }

    const ReconViewHolder fp_h(fp_bool.data(), fp_bool.size(), WasmDType::Bool, fp_shape);
    const slimcv::ReconstructionFootprint rf{fp_h.view, {offset.data(), offset.size()}};
    const auto req = slimcv::reconstruction_requirements(seed_h.view, mask_h.view, rf);

    slimcv::ReconstructionZero zero{};
    if (slimcv::reconstruction_negative_zero(seed_h.view, mask_h.view)) {
        zero.supplied = true;
        zero.negative = true;
    }

    std::vector<unsigned char> padded_out(req.output_bytes);
    std::vector<unsigned char> mask_buf(req.mask_bytes);
    std::vector<std::size_t> to_pad(req.samples), from_pad(req.padded_samples);
    std::vector<std::size_t> queue(req.samples), pos(req.samples), heads(req.bucket_heads);
    std::vector<std::ptrdiff_t> neighbors(req.neighbor_capacity);

    slimcv::ReconstructionBuffers bufs{
        {padded_out.data(), padded_out.size()},
        {mask_buf.data(), mask_buf.size()},
        {to_pad.data(), to_pad.size()},
        {from_pad.data(), from_pad.size()},
        {queue.data(), queue.size()},
        {pos.data(), pos.size()},
        {heads.data(), heads.size()},
        {neighbors.data(), neighbors.size()},
    };
    slimcv::reconstruction_into(seed_h.view, mask_h.view, rf, method, bufs, zero);

    const WasmDType out_dt = req.output_type == slimcv::ReconstructionType::float32
        ? WasmDType::Float32
        : WasmDType::Float64;
    WasmArray out(out_dt, seed_h.shape);
    std::vector<std::size_t> padded_shape(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        padded_shape[d] = seed_h.shape[d] + fp_shape[d] - 1;
    }
    const auto p_strides = slimcv::wasm::c_element_strides(padded_shape);
    const auto o_strides = slimcv::wasm::c_element_strides(seed_h.shape);
    const std::size_t total = out.numel();
    const std::size_t elem_sz = dtype_size(out_dt);
    for (std::size_t i = 0; i < total; ++i) {
        std::size_t rem = i;
        std::size_t p_idx = 0;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t coord = rem / o_strides[d];
            rem %= o_strides[d];
            p_idx += (coord + offset[d]) * p_strides[d];
        }
        std::memcpy(out.bytes.data() + i * elem_sz, padded_out.data() + p_idx * elem_sz, elem_sz);
    }
    return out;
}

WasmArray morphology_reconstruction(
    std::uintptr_t seed_ptr, int seed_dt, const std::vector<double>& seed_sh,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    int method_code,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    const std::vector<double>& offset_d) {
    auto sv = WasmInputView::from_wasm_heap(seed_ptr, seed_dt, seed_sh);
    auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
    if (sv.shape != mv.shape) {
        throw std::invalid_argument("seed and mask shapes must match");
    }
    if (sv.n == 0) {
        throw std::invalid_argument("zero-size array to reduction operation which has no identity");
    }
    if (method_code != 0 && method_code != 1) {
        throw std::invalid_argument("Reconstruction method can be one of 'erosion' or 'dilation'");
    }
    const auto method = method_code == 0 ? slimcv::ReconstructionMethod::dilation
                                         : slimcv::ReconstructionMethod::erosion;
    auto fpv = WasmInputView::from_wasm_heap(fp_ptr, fp_dt, fp_sh);
    auto fp_bool = to_canonical_bool(fpv);
    std::vector<std::size_t> offset(offset_d.size());
    for (std::size_t i = 0; i < offset_d.size(); ++i) {
        offset[i] = static_cast<std::size_t>(offset_d[i]);
    }
    const ReconViewHolder seed_h(sv.ptr, sv.n * dtype_size(sv.dtype), sv.dtype, sv.shape);
    const ReconViewHolder mask_h(mv.ptr, mv.n * dtype_size(mv.dtype), mv.dtype, mv.shape);
    return run_reconstruction_impl(seed_h, mask_h, std::move(fp_bool), fpv.shape, offset, method);
}

WasmArray morphology_h_extrema(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double h, std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    bool minima) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.n == 0) {
        throw std::invalid_argument("zero-size array to reduction operation maximum which has no identity");
    }
    auto fpv = WasmInputView::from_wasm_heap(fp_ptr, fp_dt, fp_sh);
    auto fp_bool = to_canonical_bool(fpv);
    std::vector<std::size_t> offset(fpv.shape.size());
    for (std::size_t d = 0; d < fpv.shape.size(); ++d) {
        if (fpv.shape[d] % 2 == 0) {
            throw std::invalid_argument("Footprint dimensions must all be odd");
        }
        offset[d] = fpv.shape[d] / 2;
    }

    const bool is_int = (iv.dtype == WasmDType::UInt8 || iv.dtype == WasmDType::Int8 ||
                         iv.dtype == WasmDType::UInt16 || iv.dtype == WasmDType::Int16 ||
                         iv.dtype == WasmDType::UInt32 || iv.dtype == WasmDType::Int32 ||
                         iv.dtype == WasmDType::UInt64 || iv.dtype == WasmDType::Int64);
    const auto method = minima ? slimcv::ReconstructionMethod::erosion
                               : slimcv::ReconstructionMethod::dilation;

    if (is_int && std::isfinite(h) && h >= 0.0 && std::trunc(h) == h && h < 18446744073709551616.0) {
        const ReconViewHolder img_h(iv.ptr, iv.n * dtype_size(iv.dtype), iv.dtype, iv.shape);
        const auto range = slimcv::h_extrema_integer_range(img_h.view);
        const std::size_t width_bits = dtype_size(iv.dtype) * 8;
        const bool is_signed = (iv.dtype == WasmDType::Int8 || iv.dtype == WasmDType::Int16 ||
                                iv.dtype == WasmDType::Int32 || iv.dtype == WasmDType::Int64);
        double ptp_d = 0.0;
        if (is_signed && width_bits < 64) {
            const std::uint64_t sign_bit = std::uint64_t{1} << (width_bits - 1);
            const std::int64_t signed_val = (range.bits & sign_bit)
                ? static_cast<std::int64_t>(range.bits | (~std::uint64_t{0} << width_bits))
                : static_cast<std::int64_t>(range.bits);
            ptp_d = static_cast<double>(signed_val);
        } else if (is_signed && width_bits == 64) {
            ptp_d = static_cast<double>(static_cast<std::int64_t>(range.bits));
        } else {
            ptp_d = static_cast<double>(range.bits);
        }
        if (h > ptp_d) {
            return WasmArray::create<std::uint8_t>(iv.shape);
        }
        if (h == 0.0) {
            throw std::invalid_argument(
                std::string("h = 0 is ambiguous, use ") +
                (minima ? "local_minima" : "local_maxima") + "() instead?");
        }
        const std::uint64_t h_u64 = static_cast<std::uint64_t>(h);
        const std::uint64_t max_uint = width_bits == 64
            ? std::numeric_limits<std::uint64_t>::max()
            : ((std::uint64_t{1} << width_bits) - 1);
        if (h_u64 > max_uint) {
            throw std::invalid_argument(
                std::string("The ") + (minima ? "added" : "subtracted") +
                " constant is not compatible with the image data type.");
        }
        WasmArray shifted(iv.dtype, iv.shape);
        slimcv::h_extrema_integer_seed_into(img_h.view, h_u64, method, {shifted.bytes.data(), shifted.bytes.size()});
        const ReconViewHolder seed_h(shifted.bytes.data(), shifted.bytes.size(), iv.dtype, iv.shape);
        WasmArray recon = run_reconstruction_impl(seed_h, img_h, std::move(fp_bool), fpv.shape, offset, method);
        const ReconViewHolder recon_h(recon.bytes.data(), recon.bytes.size(), recon.dtype, recon.shape);
        WasmArray mask = WasmArray::create<std::uint8_t>(iv.shape);
        slimcv::h_extrema_integer_mask_into(img_h.view, recon_h.view, h, method, {mask.bytes.data(), mask.bytes.size()});
        return mask;
    }

    const bool use_f32 = (iv.dtype == WasmDType::Float32);
    if (use_f32) {
        const float* src = iv.as_typed<float>();
        float min_v = src[0], max_v = src[0];
        for (std::size_t i = 1; i < iv.n; ++i) {
            if (src[i] < min_v) min_v = src[i];
            if (src[i] > max_v) max_v = src[i];
        }
        if (h > static_cast<double>(max_v - min_v)) {
            return WasmArray::create<std::uint8_t>(iv.shape);
        }
        if (h == 0.0) {
            throw std::invalid_argument(
                std::string("h = 0 is ambiguous, use ") +
                (minima ? "local_minima" : "local_maxima") + "() instead?");
        }
        WasmArray out = WasmArray::create<std::uint8_t>(iv.shape);
        const float hf = static_cast<float>(h);
        const float coeff = 2.0f * 1e-6f;
        WasmArray shifted = WasmArray::create<float>(iv.shape);
        float* sh = shifted.mut_ptr<float>();
        for (std::size_t i = 0; i < iv.n; ++i) {
            const float res = coeff * std::abs(src[i]);
            sh[i] = minima ? (src[i] + hf) + res : (src[i] - hf) - res;
        }
        const ReconViewHolder img_h(iv.ptr, iv.n * sizeof(float), WasmDType::Float32, iv.shape);
        const ReconViewHolder seed_h(shifted.bytes.data(), shifted.bytes.size(), WasmDType::Float32, iv.shape);
        WasmArray recon = run_reconstruction_impl(seed_h, img_h, std::move(fp_bool), fpv.shape, offset, method);
        const ReconViewHolder recon_h(recon.bytes.data(), recon.bytes.size(), recon.dtype, recon.shape);
        const auto info = slimcv::h_extrema_real_mask_into(
            img_h.view, recon_h.view, static_cast<double>(hf), method, {out.bytes.data(), out.bytes.size()});
        if (!info.admitted) {
            const float* rec = recon.ptr<float>();
            auto* dst = out.mut_ptr<std::uint8_t>();
            for (std::size_t i = 0; i < iv.n; ++i) {
                const float diff = minima ? (rec[i] - src[i]) : (src[i] - rec[i]);
                dst[i] = (diff >= hf) ? 1 : 0;
            }
        }
        return out;
    }

    auto img_f64 = view_as_const<double>(iv);
    double min_v = img_f64[0], max_v = img_f64[0];
    for (std::size_t i = 1; i < img_f64.size(); ++i) {
        const double v = img_f64[i];
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    if (h > (max_v - min_v)) {
        return WasmArray::create<std::uint8_t>(iv.shape);
    }
    if (h == 0.0) {
        throw std::invalid_argument(
            std::string("h = 0 is ambiguous, use ") +
            (minima ? "local_minima" : "local_maxima") + "() instead?");
    }
    WasmArray out = WasmArray::create<std::uint8_t>(iv.shape);
    {
        const double coeff = 2.0 * 1e-15;
        WasmArray shifted = WasmArray::create<double>(iv.shape);
        double* sh = shifted.mut_ptr<double>();
        for (std::size_t i = 0; i < iv.n; ++i) {
            const double res = coeff * std::abs(img_f64[i]);
            sh[i] = minima ? (img_f64[i] + h) + res : (img_f64[i] - h) - res;
        }
        const ReconViewHolder img_h(img_f64.data(), img_f64.size() * sizeof(double), WasmDType::Float64, iv.shape);
        const ReconViewHolder seed_h(shifted.bytes.data(), shifted.bytes.size(), WasmDType::Float64, iv.shape);
        WasmArray recon = run_reconstruction_impl(seed_h, img_h, std::move(fp_bool), fpv.shape, offset, method);
        const ReconViewHolder recon_h(recon.bytes.data(), recon.bytes.size(), recon.dtype, recon.shape);
        const auto info = slimcv::h_extrema_real_mask_into(
            img_h.view, recon_h.view, h, method, {out.bytes.data(), out.bytes.size()});
        if (!info.admitted) {
            const double* rec = recon.ptr<double>();
            auto* dst = out.mut_ptr<std::uint8_t>();
            for (std::size_t i = 0; i < iv.n; ++i) {
                const double diff = minima ? (rec[i] - img_f64[i]) : (img_f64[i] - rec[i]);
                dst[i] = (diff >= h) ? 1 : 0;
            }
        }
    }
    return out;
}

template <typename T>
static WasmArray local_extrema_2d_fast(const WasmInputView& view, bool minima, int connectivity, bool allow_borders) {
    const std::size_t rows = view.shape[0];
    const std::size_t cols = view.shape[1];
    const std::size_t pad = allow_borders ? 1 : 0;
    const std::size_t stride = cols + 2 * pad;
    std::vector<std::uint8_t> flags((rows + 2 * pad) * stride, 0);
    if (allow_borders) {
        std::fill_n(flags.data(), stride, std::uint8_t{3});
        std::fill_n(flags.data() + (rows + 1) * stride, stride, std::uint8_t{3});
        for (std::size_t r = 1; r <= rows; ++r) {
            flags[r * stride] = 3;
            flags[r * stride + stride - 1] = 3;
        }
    }
    const std::size_t offset = pad * (stride + 1);
    slimcv::local_extrema_2d_into(
        view.as_typed<T>(), view.n, rows, cols,
        minima ? slimcv::LocalExtremaKind::minima : slimcv::LocalExtremaKind::maxima,
        connectivity == 1 ? slimcv::LocalExtremaNeighbors::four : slimcv::LocalExtremaNeighbors::eight,
        allow_borders,
        flags.data() + offset, flags.size() - offset, stride);
    WasmArray out = WasmArray::create<bool>({rows, cols});
    auto* dst = out.mut_ptr<std::uint8_t>();
    for (std::size_t r = 0; r < rows; ++r) {
        const auto* src_row = flags.data() + offset + r * stride;
        for (std::size_t c = 0; c < cols; ++c) {
            dst[r * cols + c] = src_row[c] == 1 ? 1 : 0;
        }
    }
    return out;
}

static WasmArray local_extrema_nd_general(
    const double* vals, const std::vector<std::size_t>& shape,
    bool minima, const std::vector<std::vector<std::ptrdiff_t>>& offsets, bool allow_borders) {
    const std::size_t ndim = shape.size();
    std::size_t total = 1;
    for (std::size_t d : shape) total *= d;
    WasmArray out = WasmArray::create<bool>(shape);
    if (total == 0) return out;

    const auto strides = slimcv::wasm::c_element_strides(shape);
    constexpr std::uint8_t unseen = 0, extremum = 1, rejected = 2, visiting = 3;
    std::vector<std::uint8_t> state(total, unseen);

    const auto is_border = [&](std::size_t idx) -> bool {
        if (allow_borders) return false;
        std::size_t rem = idx;
        for (std::size_t d = 0; d < ndim; ++d) {
            const std::size_t coord = rem / strides[d];
            rem %= strides[d];
            if (coord == 0 || coord + 1 == shape[d]) return true;
        }
        return false;
    };

    const auto better = [minima](double v, double level) {
        return minima ? (v < level) : (v > level);
    };

    std::vector<std::size_t> plateau;
    std::vector<std::size_t> coords(ndim);
    for (std::size_t idx = 0; idx < total; ++idx) {
        if (state[idx] != unseen) continue;
        if (is_border(idx)) {
            state[idx] = rejected;
            continue;
        }
        const double level = vals[idx];
        if (std::isnan(level)) {
            state[idx] = rejected;
            continue;
        }
        plateau.clear();
        plateau.push_back(idx);
        state[idx] = visiting;
        bool reject = false;
        bool has_strict = false;
        for (std::size_t qi = 0; qi < plateau.size() && !reject; ++qi) {
            const std::size_t cur = plateau[qi];
            if (is_border(cur)) {
                reject = true;
                break;
            }
            std::size_t rem = cur;
            for (std::size_t d = 0; d < ndim; ++d) {
                coords[d] = rem / strides[d];
                rem %= strides[d];
            }
            for (const auto& off : offsets) {
                bool in_bounds = true;
                std::size_t nidx = 0;
                for (std::size_t d = 0; d < ndim; ++d) {
                    const std::ptrdiff_t nc = static_cast<std::ptrdiff_t>(coords[d]) + off[d];
                    if (nc < 0 || static_cast<std::size_t>(nc) >= shape[d]) {
                        in_bounds = false;
                        break;
                    }
                    nidx += static_cast<std::size_t>(nc) * strides[d];
                }
                if (!in_bounds) continue;
                const double nv = vals[nidx];
                if (std::isnan(nv)) {
                    reject = true;
                    break;
                }
                if (nv != level) {
                    has_strict = true;
                    if (better(nv, level)) {
                        reject = true;
                        break;
                    }
                } else {
                    if (state[nidx] == rejected) {
                        reject = true;
                        break;
                    }
                    if (state[nidx] == unseen) {
                        state[nidx] = visiting;
                        plateau.push_back(nidx);
                    }
                }
            }
        }
        const std::uint8_t mark = (!reject && has_strict) ? extremum : rejected;
        for (std::size_t p : plateau) state[p] = mark;
    }

    auto* dst = out.mut_ptr<std::uint8_t>();
    for (std::size_t i = 0; i < total; ++i) {
        dst[i] = state[i] == extremum ? 1 : 0;
    }
    return out;
}

WasmArray morphology_local_extrema(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    bool minima, std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    bool has_fp, int connectivity, bool allow_borders) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const std::size_t ndim = iv.shape.size();
    if (ndim == 0) {
        throw std::invalid_argument("local_extrema requires at least 1D image");
    }

    int fast_conn = 0;
    std::vector<std::vector<std::ptrdiff_t>> offsets;
    if (!has_fp) {
        const int c = connectivity <= 0 ? static_cast<int>(ndim) : connectivity;
        if (c < 1 || c > static_cast<int>(ndim)) {
            throw std::invalid_argument("Invalid connectivity for image rank");
        }
        if (ndim == 2 && (c == 1 || c == 2)) fast_conn = c;
        std::vector<std::ptrdiff_t> cur(ndim, -1);
        while (true) {
            int l1 = 0;
            for (std::size_t d = 0; d < ndim; ++d) l1 += std::abs(cur[d]);
            if (l1 > 0 && l1 <= c) offsets.push_back(cur);
            std::size_t d = ndim;
            while (d-- > 0) {
                if (++cur[d] <= 1) break;
                cur[d] = -1;
            }
            if (d == static_cast<std::size_t>(-1)) break;
        }
    } else {
        auto fpv = WasmInputView::from_wasm_heap(fp_ptr, fp_dt, fp_sh);
        if (fpv.shape.size() != ndim) {
            throw std::invalid_argument("footprint rank must match image rank");
        }
        auto fp_bool = to_canonical_bool(fpv);
        if (ndim == 2 && fpv.shape[0] == 3 && fpv.shape[1] == 3 &&
            fp_bool[4] && fp_bool[1] && fp_bool[3] && fp_bool[5] && fp_bool[7]) {
            const bool all_c = fp_bool[0] && fp_bool[2] && fp_bool[6] && fp_bool[8];
            const bool no_c = !fp_bool[0] && !fp_bool[2] && !fp_bool[6] && !fp_bool[8];
            if (all_c) fast_conn = 2;
            else if (no_c) fast_conn = 1;
        }
        const auto fp_strides = slimcv::wasm::c_element_strides(fpv.shape);
        for (std::size_t i = 0; i < fpv.n; ++i) {
            if (!fp_bool[i]) continue;
            std::vector<std::ptrdiff_t> off(ndim);
            std::size_t rem = i;
            bool is_center = true;
            for (std::size_t d = 0; d < ndim; ++d) {
                const std::size_t coord = rem / fp_strides[d];
                rem %= fp_strides[d];
                off[d] = static_cast<std::ptrdiff_t>(coord) - static_cast<std::ptrdiff_t>(fpv.shape[d] / 2);
                if (off[d] != 0) is_center = false;
            }
            if (!is_center) offsets.push_back(std::move(off));
        }
    }

    if (fast_conn != 0 && ndim == 2 && iv.shape[0] >= 3 && iv.shape[1] >= 3) {
        switch (iv.dtype) {
            case WasmDType::UInt8: return local_extrema_2d_fast<std::uint8_t>(iv, minima, fast_conn, allow_borders);
            case WasmDType::Int8: return local_extrema_2d_fast<std::int8_t>(iv, minima, fast_conn, allow_borders);
            case WasmDType::UInt16: return local_extrema_2d_fast<std::uint16_t>(iv, minima, fast_conn, allow_borders);
            case WasmDType::Int16: return local_extrema_2d_fast<std::int16_t>(iv, minima, fast_conn, allow_borders);
            case WasmDType::UInt32: return local_extrema_2d_fast<std::uint32_t>(iv, minima, fast_conn, allow_borders);
            case WasmDType::Int32: return local_extrema_2d_fast<std::int32_t>(iv, minima, fast_conn, allow_borders);
            case WasmDType::UInt64: return local_extrema_2d_fast<std::uint64_t>(iv, minima, fast_conn, allow_borders);
            case WasmDType::Int64: return local_extrema_2d_fast<std::int64_t>(iv, minima, fast_conn, allow_borders);
            default: break;
        }
    }
    auto vals = view_as_const<double>(iv);
    return local_extrema_nd_general(vals.data(), iv.shape, minima, offsets, allow_borders);
}

static slimcv::MaxTreeType to_max_tree_type(WasmDType dt) {
    using T = slimcv::MaxTreeType;
    switch (dt) {
        case WasmDType::UInt8: return T::u8;
        case WasmDType::UInt16: return T::u16;
        case WasmDType::UInt32: return T::u32;
        case WasmDType::UInt64: return T::u64;
        case WasmDType::Int8: return T::i8;
        case WasmDType::Int16: return T::i16;
        case WasmDType::Int32: return T::i32;
        case WasmDType::Int64: return T::i64;
        case WasmDType::Float32: return T::f32;
        case WasmDType::Float64: return T::f64;
        default: throw std::invalid_argument("max_tree requires real numeric dtype");
    }
}

template <typename T>
static WasmArray invert_max_tree_image(const WasmInputView& iv) {
    WasmArray out(iv.dtype, iv.shape);
    const T* src = iv.as_typed<T>();
    T* dst = out.mut_ptr<T>();
    for (std::size_t i = 0; i < iv.n; ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            dst[i] = T{1} - src[i];
        } else if constexpr (std::is_unsigned_v<T>) {
            dst[i] = std::numeric_limits<T>::max() - src[i];
        } else {
            dst[i] = static_cast<T>(-1) - src[i];
        }
    }
    return out;
}

static WasmArray invert_for_max_tree(const WasmInputView& iv) {
    switch (iv.dtype) {
        case WasmDType::UInt8: return invert_max_tree_image<std::uint8_t>(iv);
        case WasmDType::UInt16: return invert_max_tree_image<std::uint16_t>(iv);
        case WasmDType::UInt32: return invert_max_tree_image<std::uint32_t>(iv);
        case WasmDType::UInt64: return invert_max_tree_image<std::uint64_t>(iv);
        case WasmDType::Int8: return invert_max_tree_image<std::int8_t>(iv);
        case WasmDType::Int16: return invert_max_tree_image<std::int16_t>(iv);
        case WasmDType::Int32: return invert_max_tree_image<std::int32_t>(iv);
        case WasmDType::Int64: return invert_max_tree_image<std::int64_t>(iv);
        case WasmDType::Float32: return invert_max_tree_image<float>(iv);
        case WasmDType::Float64: return invert_max_tree_image<double>(iv);
        default: throw std::invalid_argument("Unsupported dtype for max_tree invert");
    }
}

std::vector<WasmArray> morphology_max_tree(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    int operation, double threshold, int connectivity,
    std::uintptr_t parent_ptr, int parent_dt, const std::vector<double>& parent_sh,
    std::uintptr_t trav_ptr, int trav_dt, const std::vector<double>& trav_sh) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.empty() || iv.n == 0) {
        throw std::invalid_argument("max_tree requires non-empty image");
    }
    if (operation < 0 || operation > 5) {
        throw std::invalid_argument("Invalid max_tree operation");
    }
    const auto mt_type = to_max_tree_type(iv.dtype);
    const std::size_t n = iv.n;
    const std::size_t rank = iv.shape.size();
    const bool provided = (parent_ptr != 0 && trav_ptr != 0);

    ConstTypedView<std::int64_t> prov_parent, prov_trav;
    if (provided) {
        auto pv = WasmInputView::from_wasm_heap(parent_ptr, parent_dt, parent_sh);
        auto tv = WasmInputView::from_wasm_heap(trav_ptr, trav_dt, trav_sh);
        if (pv.n != n || tv.n != n) {
            throw std::invalid_argument("Provided parent/traverser size mismatch");
        }
        prov_parent = view_as_const<std::int64_t>(pv);
        prov_trav = view_as_const<std::int64_t>(tv);
    }

    if (rank == 2 || rank == 3) {
        slimcv::MaxTreeImage img_desc{iv.ptr, mt_type, n, rank, {{1, 1, 1}}};
        for (std::size_t d = 0; d < rank; ++d) img_desc.shape[d] = iv.shape[d];
        slimcv::MaxTreeParameters params{
            static_cast<slimcv::MaxTreeOperation>(operation),
            provided ? 1 : connectivity,
            threshold};

        WasmArray out_arr;
        if (operation == 1) out_arr = WasmArray::create<std::uint64_t>(iv.shape);
        else if (operation >= 2) out_arr = WasmArray(iv.dtype, iv.shape);

        WasmArray p_out, t_out;
        if (!provided) {
            p_out = WasmArray::create<std::int64_t>(iv.shape);
            t_out = WasmArray::create<std::int64_t>({n});
        }
        std::vector<std::int64_t> roots(provided ? 0 : n), scratch(provided ? 0 : n);
        std::vector<std::int64_t> low(operation >= 4 ? n * rank : 0), high(operation >= 4 ? n * rank : 0);
        std::vector<std::uint64_t> inverted((operation == 3 || operation == 5)
            ? (n * dtype_size(iv.dtype) + 7) / 8
            : 0);
        std::vector<double> attribute(operation >= 2 ? n : 0);

        slimcv::MaxTreeWorkspace ws{
            provided ? slimcv::MaxTreeSpan<std::int64_t>{nullptr, 0}
                     : slimcv::MaxTreeSpan<std::int64_t>{p_out.mut_ptr<std::int64_t>(), n},
            provided ? slimcv::MaxTreeSpan<std::int64_t>{nullptr, 0}
                     : slimcv::MaxTreeSpan<std::int64_t>{t_out.mut_ptr<std::int64_t>(), n},
            {roots.data(), roots.size()},
            {scratch.data(), scratch.size()},
            {inverted.empty() ? nullptr : inverted.data(), inverted.empty() ? 0 : n},
            {attribute.data(), attribute.size()},
            {low.data(), low.size()},
            {high.data(), high.size()}};
        slimcv::MaxTreeProvided sup = provided
            ? slimcv::MaxTreeProvided{{prov_parent.data(), n}, {prov_trav.data(), n}}
            : slimcv::MaxTreeProvided{{nullptr, 0}, {nullptr, 0}};
        slimcv::MaxTreeBuffer out_buf{
            operation ? out_arr.bytes.data() : nullptr,
            operation ? n : 0};

        if (slimcv::max_tree_ineligibility(img_desc, params, ws, out_buf, sup) == nullptr) {
            slimcv::max_tree_into(img_desc, params, ws, out_buf, sup);
            std::vector<WasmArray> res;
            if (operation == 0) {
                res.push_back(std::move(p_out));
                res.push_back(std::move(t_out));
            } else {
                res.push_back(std::move(out_arr));
            }
            return res;
        }
    }

    // Staged path for general ranks (1D or small axes < 4) using max_tree_stages
    const bool is_closing = (operation == 3 || operation == 5);
    WasmArray work_img = is_closing ? invert_for_max_tree(iv) : iv.to_owned();
    slimcv::max_tree_stages::Image s_img{work_img.bytes.data(), mt_type, n};

    WasmArray p_arr, t_arr;
    const std::int64_t* p_ptr = nullptr;
    const std::int64_t* t_ptr = nullptr;
    if (provided) {
        p_ptr = prov_parent.data();
        t_ptr = prov_trav.data();
    } else {
        p_arr = WasmArray::create<std::int64_t>(iv.shape);
        t_arr = WasmArray::create<std::int64_t>({n});
        auto* p_mut = p_arr.mut_ptr<std::int64_t>();
        auto* t_mut = t_arr.mut_ptr<std::int64_t>();
        std::fill_n(p_mut, n, std::int64_t{0});
        std::iota(t_mut, t_mut + n, std::int64_t{0});
        const WasmInputView work_view{work_img.bytes.data(), work_img.dtype, work_img.shape, n};
        auto vals = view_as_const<double>(work_view);
        std::stable_sort(t_mut, t_mut + n, [&vals](std::int64_t a, std::int64_t b) {
            return vals[static_cast<std::size_t>(a)] < vals[static_cast<std::size_t>(b)];
        });

        std::vector<std::uint8_t> mask(n, 1);
        const auto strides = slimcv::wasm::c_element_strides(iv.shape);
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t rem = i;
            for (std::size_t d = 0; d < rank; ++d) {
                const std::size_t coord = rem / strides[d];
                rem %= strides[d];
                if (coord == 0 || coord + 1 == iv.shape[d]) {
                    mask[i] = 0;
                    break;
                }
            }
        }

        std::vector<std::int32_t> shape_i32(rank);
        for (std::size_t d = 0; d < rank; ++d) shape_i32[d] = static_cast<std::int32_t>(iv.shape[d]);

        struct OffsetItem {
            std::int32_t raveled;
            double dist;
            std::vector<std::int32_t> pt;
        };
        std::vector<OffsetItem> nbrs;
        std::vector<std::int32_t> cur(rank, -1);
        while (true) {
            int l1 = 0;
            double d2 = 0.0;
            for (std::size_t d = 0; d < rank; ++d) {
                l1 += std::abs(cur[d]);
                d2 += static_cast<double>(cur[d] * cur[d]);
            }
            if (l1 > 0 && l1 <= connectivity) {
                std::int32_t rav = 0;
                for (std::size_t d = 0; d < rank; ++d) {
                    rav += cur[d] * static_cast<std::int32_t>(strides[d]);
                }
                nbrs.push_back({rav, std::sqrt(d2), cur});
            }
            std::size_t d = rank;
            while (d-- > 0) {
                if (++cur[d] <= 1) break;
                cur[d] = -1;
            }
            if (d == static_cast<std::size_t>(-1)) break;
        }
        std::stable_sort(nbrs.begin(), nbrs.end(), [](const OffsetItem& a, const OffsetItem& b) {
            return a.dist < b.dist;
        });
        std::vector<std::int32_t> structure, points;
        for (const auto& item : nbrs) {
            if (std::find(structure.begin(), structure.end(), item.raveled) == structure.end()) {
                structure.push_back(item.raveled);
                for (std::int32_t c : item.pt) points.push_back(c);
            }
        }
        std::vector<std::int64_t> roots(n, 0);
        slimcv::max_tree_stages::build(
            s_img,
            {mask.data(), mask.size()},
            {structure.data(), structure.size()},
            {shape_i32.data(), shape_i32.size()},
            {points.data(), points.size()},
            {p_mut, n},
            {t_mut, n},
            {roots.data(), roots.size()});
        p_ptr = p_mut;
        t_ptr = t_mut;
    }

    if (operation == 0) {
        std::vector<WasmArray> res;
        res.push_back(std::move(p_arr));
        res.push_back(std::move(t_arr));
        return res;
    }

    const slimcv::max_tree_stages::Tree tree{{p_ptr, n}, {t_ptr, n}};
    if (operation == 1) {
        WasmArray out = WasmArray::create<std::uint64_t>(iv.shape);
        std::fill_n(out.mut_ptr<std::uint64_t>(), n, std::uint64_t{1});
        slimcv::max_tree_stages::local_maxima(s_img, {out.mut_ptr<std::uint64_t>(), n}, tree);
        std::vector<WasmArray> res;
        res.push_back(std::move(out));
        return res;
    }

    std::vector<double> attr(n, 1.0);
    if (operation == 2 || operation == 3) {
        slimcv::max_tree_stages::area(s_img, tree, {attr.data(), attr.size()});
    } else {
        std::vector<std::int32_t> shape_i32(rank);
        for (std::size_t d = 0; d < rank; ++d) shape_i32[d] = static_cast<std::int32_t>(iv.shape[d]);
        std::vector<double> low(n * rank), high(n * rank);
        const auto strides = slimcv::wasm::c_element_strides(iv.shape);
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t rem = i;
            for (std::size_t d = 0; d < rank; ++d) {
                const double coord = static_cast<double>(rem / strides[d]);
                rem %= strides[d];
                low[i * rank + d] = coord;
                high[i * rank + d] = coord;
            }
        }
        slimcv::max_tree_stages::extension(
            s_img, {shape_i32.data(), shape_i32.size()}, tree, {attr.data(), attr.size()},
            {low.data(), n, rank, rank, 1}, {high.data(), n, rank, rank, 1});
    }

    WasmArray out = work_img;
    slimcv::max_tree_stages::direct_filter(
        s_img, {out.bytes.data(), n}, tree, {attr.data(), attr.size()}, threshold);
    if (is_closing) {
        WasmInputView ov{out.bytes.data(), out.dtype, out.shape, out.numel()};
        out = invert_for_max_tree(ov);
    }
    std::vector<WasmArray> res;
    res.push_back(std::move(out));
    return res;
}

// Exact 2D Euclidean Distance Transform matching scipy.ndimage.distance_transform_edt
static std::vector<double> compute_edt_2d(const std::uint8_t* fg, std::size_t rows, std::size_t cols) {
    const std::size_t n = rows * cols;
    std::vector<double> dist(n, 0.0);
    if (n == 0) return dist;

    std::vector<std::int32_t> f_row(n);
    std::vector<std::int32_t> f_col(n);
    bool any_bg = false;

    for (std::size_t c = 0; c < cols; ++c) {
        std::int32_t last = -1;
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t idx = r * cols + c;
            if (fg[idx] == 0) {
                last = static_cast<std::int32_t>(r);
                any_bg = true;
            }
            f_row[idx] = last;
        }
        if (last < 0) continue;
        for (std::size_t r = rows; r-- > 0;) {
            const std::size_t idx = r * cols + c;
            const std::int32_t prev = f_row[idx];
            if (prev == static_cast<std::int32_t>(r)) {
                last = prev;
            } else if (prev < 0 || last - static_cast<std::int32_t>(r) < static_cast<std::int32_t>(r) - prev) {
                f_row[idx] = last;
            }
        }
    }

    if (!any_bg) {
        for (std::size_t r = 0; r < rows; ++r) {
            const double dr = static_cast<double>(r + 1);
            for (std::size_t c = 0; c < cols; ++c) {
                const double dc = static_cast<double>(c);
                dist[r * cols + c] = std::sqrt(dr * dr + dc * dc);
            }
        }
        return dist;
    }

    struct Site {
        std::int32_t r;
        std::int32_t c;
        double ortho;
    };
    std::vector<Site> env;
    env.reserve(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        env.clear();
        for (std::size_t c = 0; c < cols; ++c) {
            const std::int32_t fr = f_row[r * cols + c];
            if (fr < 0) continue;
            const double dr = static_cast<double>(fr - static_cast<std::int32_t>(r));
            const Site next{fr, static_cast<std::int32_t>(c), dr * dr};
            while (env.size() >= 2) {
                const auto& a = env[env.size() - 2];
                const auto& b = env.back();
                const double left = static_cast<double>(b.c - a.c);
                const double right = static_cast<double>(next.c - b.c);
                const double len = left + right;
                const double gap = len * b.ortho - right * a.ortho - left * next.ortho;
                if (gap - left * right * len > 0.0) env.pop_back();
                else break;
            }
            env.push_back(next);
        }
        std::size_t s = 0;
        for (std::size_t c = 0; c < cols; ++c) {
            const auto sqd = [&](const Site& st) {
                const double dc = static_cast<double>(st.c - static_cast<std::int32_t>(c));
                return st.ortho + dc * dc;
            };
            double best = sqd(env[s]);
            while (s + 1 < env.size()) {
                const double nxt = sqd(env[s + 1]);
                if (best <= nxt) break;
                best = nxt;
                ++s;
            }
            dist[r * cols + c] = std::sqrt(best);
        }
    }
    return dist;
}

std::vector<WasmArray> morphology_medial_axis(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    bool return_distance, bool has_seed, double seed_d) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2 || iv.shape[0] == 0 || iv.shape[1] == 0) {
        throw std::invalid_argument("medial_axis expects non-empty 2D image");
    }
    const std::size_t rows = iv.shape[0];
    const std::size_t cols = iv.shape[1];
    auto img_bool = to_canonical_bool(iv);
    std::vector<std::uint8_t> mask_bool;
    bool has_mask = (mask_ptr != 0);
    if (has_mask) {
        auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
        if (mv.shape != iv.shape) {
            throw std::invalid_argument("medial_axis mask shape must match image shape");
        }
        mask_bool = to_canonical_bool(mv);
    }

    std::vector<std::uint8_t> fg(iv.n);
    std::size_t fg_count = 0;
    for (std::size_t i = 0; i < iv.n; ++i) {
        fg[i] = has_mask ? (img_bool[i] & mask_bool[i]) : img_bool[i];
        fg_count += fg[i];
    }

    auto dist = compute_edt_2d(fg.data(), rows, cols);
    std::vector<std::int64_t> priorities(fg_count);
    std::iota(priorities.begin(), priorities.end(), std::int64_t{0});
    const std::uint64_t seed = has_seed
        ? static_cast<std::uint64_t>(seed_d)
        : static_cast<std::uint64_t>(0x9e3779b97f4a7c15ULL);
    std::mt19937_64 rng(seed);
    std::shuffle(priorities.begin(), priorities.end(), rng);

    std::vector<std::uint8_t> skel;
    if (rows <= slimcv::medial_axis_max_extent && cols <= slimcv::medial_axis_max_extent) {
        slimcv::medial_axis_ordered(fg.data(), dist.data(), dist.size(),
                                       priorities.data(), priorities.size(),
                                       rows, cols, skel);
    } else {
        static constexpr std::array<std::uint8_t, 256> keep_lut{
            1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0,
            0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        };
        const std::size_t pitch = cols + 2;
        std::vector<std::uint8_t> state((rows + 2) * pitch, 0);
        for (std::size_t r = 0; r < rows; ++r) {
            std::copy_n(fg.data() + r * cols, cols, state.data() + (r + 1) * pitch + 1);
        }
        const auto nbr_code = [&](std::size_t off) -> unsigned {
            const auto* p = state.data() + off;
            const auto* t = p - pitch;
            const auto* b = p + pitch;
            return t[-1] | (t[0] << 1) | (t[1] << 2) | (p[-1] << 3) | (p[1] << 4) |
                   (b[-1] << 5) | (b[0] << 6) | (b[1] << 7);
        };
        struct Site {
            double d;
            unsigned score;
            std::size_t off;
        };
        std::vector<Site> sites(fg_count);
        std::size_t k = 0;
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                if (!fg[r * cols + c]) continue;
                const std::size_t off = (r + 1) * pitch + (c + 1);
                const unsigned code = nbr_code(off);
                unsigned score = 8;
                for (unsigned bits = code; bits; bits >>= 1) score -= (bits & 1);
                sites[static_cast<std::size_t>(priorities[k++])] = {dist[r * cols + c], score, off};
            }
        }
        std::stable_sort(sites.begin(), sites.end(), [](const Site& a, const Site& b) {
            return std::tie(a.d, a.score) < std::tie(b.d, b.score);
        });
        for (const auto& st : sites) {
            state[st.off] = keep_lut[nbr_code(st.off)];
        }
        skel.resize(iv.n);
        for (std::size_t r = 0; r < rows; ++r) {
            std::copy_n(state.data() + (r + 1) * pitch + 1, cols, skel.data() + r * cols);
        }
    }

    if (has_mask) {
        for (std::size_t i = 0; i < iv.n; ++i) {
            if (!mask_bool[i]) skel[i] = img_bool[i];
        }
    }

    std::vector<WasmArray> res;
    res.push_back(WasmArray::from_vector(skel, iv.shape));
    res.back().dtype = WasmDType::Bool;
    if (return_distance) {
        res.push_back(WasmArray::from_vector(dist, iv.shape));
    }
    return res;
}

WasmArray morphology_skeletonize(std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
                                 const std::string& method) {
    if (!method.empty() && method != "zhang") {
        throw std::invalid_argument("Only method='zhang' (or None) is supported for skeletonize in WASM");
    }
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2 || iv.shape[0] == 0 || iv.shape[1] == 0) {
        throw std::invalid_argument("skeletonize expects non-empty 2D image");
    }
    std::vector<std::uint8_t> skel;
    if (iv.dtype == WasmDType::Bool || iv.dtype == WasmDType::UInt8) {
        if (!slimcv::skeletonize_zhang(iv.as_typed<std::uint8_t>(), iv.shape[0], iv.shape[1],
                                          slimcv::SkeletonizeInput::uint8, skel)) {
            throw std::invalid_argument("skeletonize input exceeds 512x512 domain or is invalid");
        }
    } else {
        auto mask = to_canonical_bool(iv);
        if (!slimcv::skeletonize_zhang(mask.data(), iv.shape[0], iv.shape[1],
                                          slimcv::SkeletonizeInput::boolean, skel)) {
            throw std::invalid_argument("skeletonize input exceeds 512x512 domain or is invalid");
        }
    }
    WasmArray out = WasmArray::create<bool>(iv.shape);
    std::memcpy(out.bytes.data(), skel.data(), skel.size());
    return out;
}

WasmArray morphology_thin(std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
                          double max_num_iter_d) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2 || iv.shape[0] == 0 || iv.shape[1] == 0) {
        throw std::invalid_argument("thin expects non-empty 2D image");
    }
    const std::size_t max_iter = max_num_iter_d < 0 ? 0 : static_cast<std::size_t>(max_num_iter_d);
    auto mask = to_canonical_bool(iv);
    WasmArray out = WasmArray::create<bool>(iv.shape);
    if (!slimcv::thin_into(mask.data(), iv.shape[0], iv.shape[1], true, max_iter, out.mut_ptr<std::uint8_t>())) {
        throw std::invalid_argument("thin input exceeds 512x512 or iteration cap 512");
    }
    return out;
}

WasmArray morphology_convex_hull_image(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    bool offset_coordinates, bool include_borders) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2) {
        throw std::invalid_argument("convex_hull_image expects 2D image");
    }
    const std::size_t rows = iv.shape[0];
    const std::size_t cols = iv.shape[1];
    WasmArray out = WasmArray::create<bool>(iv.shape);
    if (rows == 0 || cols == 0) return out;
    auto mask = to_canonical_bool(iv);
    if (slimcv::convex_hull_image_into(mask.data(), rows, cols, offset_coordinates, include_borders,
                                          out.mut_ptr<std::uint8_t>())) {
        return out;
    }
    std::size_t fg_count = 0;
    std::size_t first_r = 0, first_c = 0, last_r = 0, last_c = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            if (mask[r * cols + c]) {
                if (fg_count == 0) {
                    first_r = r;
                    first_c = c;
                }
                last_r = r;
                last_c = c;
                ++fg_count;
            }
        }
    }
    if (fg_count == 0) {
        return out;
    }
    if (!offset_coordinates && include_borders) {
        auto* dst = out.mut_ptr<std::uint8_t>();
        if (fg_count == 1) {
            dst[first_r * cols + first_c] = 1;
        } else {
            // Degenerate collinear hull with borders included: keep original points
            for (std::size_t i = 0; i < mask.size(); ++i) {
                dst[i] = mask[i];
            }
        }
        return out;
    }
    if (rows > slimcv::convex_hull_image_max_extent || cols > slimcv::convex_hull_image_max_extent) {
        throw std::invalid_argument("convex_hull_image exceeds 512x512 extent limit");
    }
    return out;
}

WasmArray morphology_convex_hull_object(std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
                                         int connectivity) {
    if (connectivity != 1 && connectivity != 2) {
        throw std::invalid_argument("`connectivity` must be either 1 or 2.");
    }
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2) {
        throw std::invalid_argument("Input must be a 2D image");
    }
    WasmArray out = WasmArray::create<bool>(iv.shape);
    if (iv.n == 0) return out;
    auto mask = to_canonical_bool(iv);
    if (!slimcv::convex_hull_object_into(mask.data(), iv.shape[0], iv.shape[1], connectivity,
                                            out.mut_ptr<std::uint8_t>())) {
        throw std::invalid_argument("convex_hull_object exceeds 512x512 extent limit");
    }
    return out;
}

MorphologyLabelResult morphology_label(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    bool has_bg, double bg_d, int connectivity) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const bool boolean = (iv.dtype == WasmDType::Bool);

    // Squeeze size-1 axes to support degenerate 1-length axes like (1, H, W)
    std::vector<std::size_t> active_shape;
    if (boolean) {
        active_shape = iv.shape;
    } else {
        for (std::size_t d : iv.shape) {
            if (d != 1) active_shape.push_back(d);
        }
        if (active_shape.empty() && !iv.shape.empty()) {
            active_shape.push_back(1);
        }
    }
    const std::size_t ndim = active_shape.size();
    if (ndim < 1 || ndim > 3) {
        throw std::invalid_argument("Only images of dimension 1-3 are supported");
    }
    const int conn = connectivity <= 0 ? static_cast<int>(ndim) : connectivity;
    if (conn < 1 || conn > static_cast<int>(ndim)) {
        throw std::invalid_argument("Connectivity out of range for image dimension");
    }

    WasmArray out = WasmArray::create<WasmIntP>(iv.shape);
    std::size_t count = 0;

    if (boolean) {
        const std::uint8_t bg = (has_bg && bg_d == 1.0) ? 1 : 0;
        const auto bool_keys = to_canonical_bool(iv);
        std::vector<std::intptr_t> labels(iv.n);
        if constexpr (sizeof(std::intptr_t) == 4) {
            count = slimcv::components_label_bool_into(bool_keys.data(), labels.data(), false, active_shape, bg, conn);
        } else {
            count = slimcv::components_label_bool_into(bool_keys.data(), labels.data(), true, active_shape, bg, conn);
        }
        if (!labels.empty()) {
            std::memcpy(out.bytes.data(), labels.data(), labels.size() * sizeof(std::intptr_t));
        }
    } else {
        slimcv::ComponentsView cv{};
        cv.data = iv.ptr;
        cv.type = to_pixel_type(iv.dtype);
        cv.shape = active_shape;
        cv.strides = c_strides_bytes(active_shape, dtype_size(iv.dtype));
        std::vector<std::intptr_t> prepared(iv.n);
        slimcv::components_prepare_index_into(cv, prepared.data());
        const std::intptr_t bg = has_bg ? static_cast<std::intptr_t>(bg_d) : 0;
        std::vector<std::intptr_t> labels(iv.n);
        count = slimcv::components_label_index_into(prepared.data(), labels.data(), active_shape, bg, conn);
        if (!labels.empty()) {
            std::memcpy(out.bytes.data(), labels.data(), labels.size() * sizeof(std::intptr_t));
        }
    }

    return MorphologyLabelResult{std::move(out), static_cast<double>(count)};
}

static WasmArray remove_small_objects_impl(const WasmInputView& iv, double max_size, int connectivity) {
    if (iv.dtype != WasmDType::Bool &&
        iv.dtype != WasmDType::UInt8 && iv.dtype != WasmDType::Int8 &&
        iv.dtype != WasmDType::UInt16 && iv.dtype != WasmDType::Int16 &&
        iv.dtype != WasmDType::UInt32 && iv.dtype != WasmDType::Int32 &&
        iv.dtype != WasmDType::UInt64 && iv.dtype != WasmDType::Int64) {
        throw std::invalid_argument("Only bool or integer image types are supported");
    }
    WasmArray out = iv.to_owned();
    if (iv.n == 0 || max_size == 0.0) {
        return out;
    }

    std::vector<std::intptr_t> components(iv.n);
    if (iv.dtype == WasmDType::Bool) {
        auto bool_keys = to_canonical_bool(iv);
        if (iv.shape.empty()) {
            components[0] = bool_keys[0] ? 1 : 0;
        } else {
            const int conn = std::clamp(connectivity, 1, static_cast<int>(iv.shape.size()));
            if (connectivity < 1) {
                for (std::size_t i = 0; i < iv.n; ++i) {
                    components[i] = bool_keys[i] ? static_cast<std::intptr_t>(i + 1) : 0;
                }
            } else {
                slimcv::components_label_bool_into(
                    bool_keys.data(), components.data(),
                    sizeof(std::intptr_t) == 8, iv.shape, 0, conn);
            }
        }
    } else {
        slimcv::ComponentsView cv{};
        cv.data = iv.ptr;
        cv.type = to_pixel_type(iv.dtype);
        cv.shape = iv.shape;
        cv.strides = c_strides_bytes(iv.shape, dtype_size(iv.dtype));
        if (slimcv::consumer_min_negative(cv)) {
            throw std::invalid_argument(
                "Negative value labels are not supported. Try relabeling the input with `label`.");
        }
        slimcv::components_prepare_index_into(cv, components.data());
    }

    const auto counts = slimcv::consumer_count(components.data(), components.size());
    slimcv::ConsumerRaster target{};
    target.data = out.bytes.data();
    target.shape = out.shape;
    target.itemsize = dtype_size(out.dtype);
    target.strides = c_strides_bytes(out.shape, target.itemsize);
    slimcv::consumer_filter_into(components.data(), counts, max_size, target);
    return out;
}

WasmArray morphology_remove_small_objects(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double max_size, int connectivity) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    return remove_small_objects_impl(iv, max_size, connectivity);
}

WasmArray morphology_remove_small_holes(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double max_size, int connectivity) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.dtype != WasmDType::Bool &&
        iv.dtype != WasmDType::UInt8 && iv.dtype != WasmDType::Int8 &&
        iv.dtype != WasmDType::UInt16 && iv.dtype != WasmDType::Int16 &&
        iv.dtype != WasmDType::UInt32 && iv.dtype != WasmDType::Int32 &&
        iv.dtype != WasmDType::UInt64 && iv.dtype != WasmDType::Int64) {
        throw std::invalid_argument("Only bool or integer image types are supported");
    }
    auto bool_keys = to_canonical_bool(iv);
    for (auto& b : bool_keys) b = b ? 0 : 1;
    const WasmInputView inv_view{bool_keys.data(), WasmDType::Bool, iv.shape, iv.n};
    WasmArray filtered = remove_small_objects_impl(inv_view, max_size, connectivity);
    auto* p = filtered.mut_ptr<std::uint8_t>();
    for (std::size_t i = 0; i < filtered.numel(); ++i) {
        p[i] = p[i] ? 0 : 1;
    }
    return filtered;
}

template <typename T>
static WasmArray remove_by_dist_typed(
    const WasmInputView& iv, const std::vector<double>& spacing,
    double min_distance, slimcv::ObjectDistanceNorm norm,
    const double* prio_ptr, std::size_t prio_count) {
    WasmArray out(iv.dtype, iv.shape);
    const bool ok = slimcv::remove_objects_by_distance_into<T>(
        iv.as_typed<T>(), iv.n, iv.shape.size(), iv.shape.data(),
        spacing.data(), min_distance, norm, prio_ptr, prio_count,
        out.mut_ptr<T>(), out.numel());
    if (!ok) {
        throw std::invalid_argument("remove_objects_by_distance labels or priorities outside supported range");
    }
    return out;
}

WasmArray morphology_remove_objects_by_distance(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double min_distance, double p_norm, const std::vector<double>& spacing,
    std::uintptr_t prio_ptr, int prio_dt, const std::vector<double>& prio_sh) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.empty() || iv.shape.size() > 3) {
        throw std::invalid_argument("remove_objects_by_distance supports 1D to 3D images");
    }
    if (spacing.size() != iv.shape.size()) {
        throw std::invalid_argument("spacing length must match image rank");
    }
    slimcv::ObjectDistanceNorm norm;
    if (p_norm == 1.0) norm = slimcv::ObjectDistanceNorm::manhattan;
    else if (p_norm == 2.0) norm = slimcv::ObjectDistanceNorm::euclidean;
    else if (std::isinf(p_norm) && p_norm > 0.0) norm = slimcv::ObjectDistanceNorm::chebyshev;
    else throw std::invalid_argument("p_norm must be 1, 2, or inf");

    ConstTypedView<double> prio;
    if (prio_ptr != 0) {
        auto pv = WasmInputView::from_wasm_heap(prio_ptr, prio_dt, prio_sh);
        prio = view_as_const<double>(pv);
    }
    const double* pp = prio.empty() ? nullptr : prio.data();
    const std::size_t pn = prio.size();

    switch (iv.dtype) {
        case WasmDType::Int8: return remove_by_dist_typed<std::int8_t>(iv, spacing, min_distance, norm, pp, pn);
        case WasmDType::UInt8: return remove_by_dist_typed<std::uint8_t>(iv, spacing, min_distance, norm, pp, pn);
        case WasmDType::Int16: return remove_by_dist_typed<std::int16_t>(iv, spacing, min_distance, norm, pp, pn);
        case WasmDType::UInt16: return remove_by_dist_typed<std::uint16_t>(iv, spacing, min_distance, norm, pp, pn);
        case WasmDType::Int32: return remove_by_dist_typed<std::int32_t>(iv, spacing, min_distance, norm, pp, pn);
        case WasmDType::UInt32: return remove_by_dist_typed<std::uint32_t>(iv, spacing, min_distance, norm, pp, pn);
        case WasmDType::Int64: return remove_by_dist_typed<std::int64_t>(iv, spacing, min_distance, norm, pp, pn);
        case WasmDType::UInt64: return remove_by_dist_typed<std::uint64_t>(iv, spacing, min_distance, norm, pp, pn);
        default: throw std::invalid_argument("remove_objects_by_distance requires integer label_image");
    }
}

} // namespace slimcv::wasm::morphology

namespace slimcv::wasm::capi_detail {

int binary_erosion_2d_raw(const std::uint8_t* src, std::uint8_t* dst,
                          std::size_t h, std::size_t w,
                          const std::uint8_t* fp_u8, std::size_t fh, std::size_t fw,
                          int mode_code) {
    if (h < 3 || w < 3) return -1;
    if (mode_code < 5 || mode_code > 7) return -1;
    if (fp_u8 == nullptr) {
        static const std::vector<std::ptrdiff_t> default_cross_offsets = {
            -1, 0,
            0, -1, 0, 0, 0, 1,
            1, 0
        };
        slimcv::wasm::morphology::binary_morph_step_2d(
            src, dst, h, w, default_cross_offsets, true, mode_code, false);
        return 0;
    }
    std::vector<std::ptrdiff_t> offsets;
    const std::ptrdiff_t cr = static_cast<std::ptrdiff_t>(fh / 2);
    const std::ptrdiff_t cc = static_cast<std::ptrdiff_t>(fw / 2);
    offsets.reserve(fh * fw * 2);
    for (std::size_t r = 0; r < fh; ++r) {
        const std::ptrdiff_t dr = static_cast<std::ptrdiff_t>(r) - cr;
        const std::size_t base = r * fw;
        for (std::size_t c = 0; c < fw; ++c) {
            if (fp_u8[base + c] != 0) {
                offsets.push_back(dr);
                offsets.push_back(static_cast<std::ptrdiff_t>(c) - cc);
            }
        }
    }
    if (offsets.empty()) return -1;
    slimcv::wasm::morphology::binary_morph_step_2d(
        src, dst, h, w, offsets, true, mode_code, false);
    return 0;
}

} // namespace slimcv::wasm::capi_detail

EMSCRIPTEN_BINDINGS(slimcv_morphology) {
    using namespace emscripten;
    using namespace slimcv::wasm::morphology;

    value_object<MorphologyLabelResult>("morphology_LabelResult")
        .field("labels", &MorphologyLabelResult::labels)
        .field("count", &MorphologyLabelResult::count);

    function("morphology_footprint_dense", &morphology_footprint_dense);
    function("morphology_footprint_sphere_counts", &morphology_footprint_sphere_counts);
    function("morphology_footprint_cross_costs", &morphology_footprint_cross_costs);
    function("morphology_footprint_cross_sums", &morphology_footprint_cross_sums);
    function("morphology_footprint_element", &morphology_footprint_element);
    function("morphology_footprint_ellipse", &morphology_footprint_ellipse);
    function("morphology_footprint_hull", &morphology_footprint_hull);
    function("morphology_footprint_octahedron", &morphology_footprint_octahedron);
    function("morphology_footprint_pad", &morphology_footprint_pad);
    function("morphology_run", &morphology_run);
    function("morphology_isotropic", &morphology_isotropic);
    function("morphology_flood", &morphology_flood);
    function("morphology_flood_fill", &morphology_flood_fill);
    function("morphology_reconstruction", &morphology_reconstruction);
    function("morphology_h_extrema", &morphology_h_extrema);
    function("morphology_local_extrema", &morphology_local_extrema);
    function("morphology_max_tree", &morphology_max_tree);
    function("morphology_medial_axis", &morphology_medial_axis);
    function("morphology_skeletonize", &morphology_skeletonize);
    function("morphology_thin", &morphology_thin);
    function("morphology_convex_hull_image", &morphology_convex_hull_image);
    function("morphology_convex_hull_object", &morphology_convex_hull_object);
    function("morphology_label", &morphology_label);
    function("morphology_remove_small_objects", &morphology_remove_small_objects);
    function("morphology_remove_small_holes", &morphology_remove_small_holes);
    function("morphology_remove_objects_by_distance", &morphology_remove_objects_by_distance);
}
