#include "wasm_ndarray.hpp"
#include "wasm_execution.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/hausdorff.hpp"
#include "slimcv/label_pair_metrics.hpp"
#include "slimcv/metrics.hpp"
#include "slimcv/normalized_mutual_information.hpp"
#include "slimcv/structural_similarity.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "uniform_filter.hpp"
#include "slimcv/variation_of_information.hpp"
#include <emscripten/bind.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv::wasm::metrics {

namespace {

bool is_complex(WasmDType dt) {
    return dt == WasmDType::Complex64 || dt == WasmDType::Complex128;
}

MetricImageView make_metric_view(const WasmInputView& v, bool scalar_as_1d = false) {
    MetricImageView mv;
    mv.data = v.ptr;
    mv.type = to_pixel_type(v.dtype);
    mv.half = false;
    mv.swap = false;
    if (v.shape.empty() && scalar_as_1d) {
        mv.shape = {1};
        mv.strides = {static_cast<std::ptrdiff_t>(dtype_size(v.dtype))};
        return mv;
    }
    mv.shape = v.shape;
    mv.strides.resize(v.shape.size());
    std::ptrdiff_t stride = static_cast<std::ptrdiff_t>(dtype_size(v.dtype));
    for (std::size_t i = v.shape.size(); i-- > 0;) {
        mv.strides[i] = stride;
        stride *= static_cast<std::ptrdiff_t>(v.shape[i]);
    }
    return mv;
}

bool is_integer_or_bool(WasmDType dt) {
    return dt == WasmDType::Bool || dt == WasmDType::UInt8 || dt == WasmDType::Int8 ||
           dt == WasmDType::UInt16 || dt == WasmDType::Int16 || dt == WasmDType::UInt32 ||
           dt == WasmDType::Int32 || dt == WasmDType::UInt64 || dt == WasmDType::Int64;
}

struct MaskBytesView {
    std::vector<std::uint8_t> owned;
    const std::uint8_t* ptr = nullptr;

    explicit MaskBytesView(const WasmInputView& v) {
        if (v.n == 0) {
            ptr = nullptr;
            return;
        }
        if (v.dtype == WasmDType::Bool || v.dtype == WasmDType::UInt8) {
            ptr = v.as_typed<std::uint8_t>();
            return;
        }
        owned.resize(v.n);
        auto fill = [&](const auto* src) {
            for (std::size_t i = 0; i < v.n; ++i) {
                owned[i] = (src[i] != 0) ? 1 : 0;
            }
        };
        switch (v.dtype) {
            case WasmDType::Int8: fill(v.as_typed<std::int8_t>()); break;
            case WasmDType::UInt16: fill(v.as_typed<std::uint16_t>()); break;
            case WasmDType::Int16: fill(v.as_typed<std::int16_t>()); break;
            case WasmDType::UInt32: fill(v.as_typed<std::uint32_t>()); break;
            case WasmDType::Int32: fill(v.as_typed<std::int32_t>()); break;
            case WasmDType::UInt64: fill(v.as_typed<std::uint64_t>()); break;
            case WasmDType::Int64: fill(v.as_typed<std::int64_t>()); break;
            case WasmDType::Float32: fill(v.as_typed<float>()); break;
            case WasmDType::Float64: fill(v.as_typed<double>()); break;
            default: throw std::invalid_argument("Unsupported mask dtype");
        }
        ptr = owned.data();
    }

    const std::uint8_t* data() const noexcept { return ptr; }
};

std::vector<std::vector<int>> extract_mask_points(const std::uint8_t* bytes, const std::vector<std::size_t>& shape) {
    const std::size_t rank = shape.size();
    std::size_t total = 1;
    for (std::size_t d : shape) total *= d;
    std::vector<std::vector<int>> pts;
    for (std::size_t idx = 0; idx < total; ++idx) {
        if (!bytes[idx]) continue;
        std::vector<int> coord(rank);
        std::size_t rem = idx;
        for (std::size_t a = rank; a-- > 0;) {
            coord[a] = static_cast<int>(rem % shape[a]);
            rem /= shape[a];
        }
        pts.push_back(std::move(coord));
    }
    return pts;
}

double nmi_entropy_from_counts(const std::vector<std::uint64_t>& counts,
                               std::size_t rows, std::size_t cols,
                               const std::vector<double>& w0,
                               const std::vector<double>& w1) {
    std::uint64_t included = 0;
    std::size_t occupied = 0;
    for (auto c : counts) {
        included += c;
        if (c != 0) ++occupied;
    }
    if (included == 0 || occupied <= 1) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const std::size_t cells = rows * cols;
    std::vector<double> density(cells);
    std::vector<double> row_vals(rows, 0.0), col_vals(cols, 0.0);
    double total = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const std::size_t idx = r * cols + c;
            const double val = (static_cast<double>(counts[idx]) / w0[r]) / w1[c] / static_cast<double>(included);
            density[idx] = val;
            total += val;
            row_vals[r] += val;
            col_vals[c] += val;
        }
    }
    auto calc_ent = [&](const std::vector<double>& vals) {
        double h = 0.0;
        for (double v : vals) {
            if (v > 0.0) {
                const double p = v / total;
                if (p > 0.0) h += -p * std::log(p);
            }
        }
        return h;
    };
    const double h0 = calc_ent(col_vals);
    const double h1 = calc_ent(row_vals);
    const double hj = calc_ent(density);
    return (h0 + h1) / hj;
}

enum class CsrCoordinates { original, compact };

// Only the metric reductions can renumber labels. Public CSR coordinates are int32.
std::size_t csr_axis_extent(const std::int64_t* labels, std::size_t count, CsrCoordinates coordinates,
                            std::vector<std::int64_t>& unique_labels) {
    if (count == 0) return 0;
    if (coordinates == CsrCoordinates::original) {
        const auto [lo, hi] = std::minmax_element(labels, labels + count);
        if (*lo < 0) throw std::invalid_argument("contingency_table requires non-negative label coordinates");
        if (*hi >= std::numeric_limits<std::int32_t>::max()) {
            throw std::overflow_error("contingency_table shape exceeds the int32 range");
        }
        return static_cast<std::size_t>(*hi) + 1;
    }
    unique_labels.assign(labels, labels + count);
    std::sort(unique_labels.begin(), unique_labels.end());
    unique_labels.erase(std::unique(unique_labels.begin(), unique_labels.end()), unique_labels.end());
    return unique_labels.size();
}

detail::LabelPairCsr build_csr_fallback(const std::int64_t* truth, const std::int64_t* test, std::size_t count,
                                        const std::vector<std::int64_t>& ignored, bool normalize,
                                        CsrCoordinates coordinates) {
    detail::LabelPairCsr csr;
    std::vector<std::int64_t> urows, ucols;
    csr.rows = csr_axis_extent(truth, count, coordinates, urows);
    csr.columns = csr_axis_extent(test, count, coordinates, ucols);
    if (csr.rows >= csr.indptr.max_size()) {
        throw std::length_error("contingency_table row pointers exceed addressable memory");
    }
    std::vector<std::int64_t> sorted_ign = ignored;
    std::sort(sorted_ign.begin(), sorted_ign.end());
    auto is_ignored = [&](std::int64_t v) {
        return !sorted_ign.empty() && std::binary_search(sorted_ign.begin(), sorted_ign.end(), v);
    };

    std::size_t kept = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!is_ignored(truth[i])) ++kept;
    }
    const double unit_weight = normalize && kept > 0 ? 1.0 / static_cast<double>(kept) : 1.0;
    const double ignored_weight = normalize && kept == 0 ? std::numeric_limits<double>::quiet_NaN() : 0.0;

    std::map<std::pair<std::int64_t, std::int64_t>, double> acc;
    for (std::size_t i = 0; i < count; ++i) {
        acc[{truth[i], test[i]}] += is_ignored(truth[i]) ? ignored_weight : unit_weight;
    }
    if (coordinates == CsrCoordinates::original && acc.size() > std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error("contingency_table row offsets exceed the int32 range");
    }

    csr.total_samples = count;
    csr.kept_samples = kept;
    csr.indptr.assign(csr.rows + 1, 0);
    for (const auto& [labels, weight] : acc) {
        auto [row, column] = labels;
        if (coordinates == CsrCoordinates::compact) {
            row = std::lower_bound(urows.begin(), urows.end(), row) - urows.begin();
            column = std::lower_bound(ucols.begin(), ucols.end(), column) - ucols.begin();
        }
        ++csr.indptr[static_cast<std::size_t>(row) + 1];
        csr.indices.push_back(column);
        csr.data.push_back(weight);
    }
    for (std::size_t r = 0; r < csr.rows; ++r) {
        csr.indptr[r + 1] += csr.indptr[r];
    }
    return csr;
}

std::vector<double> rand_from_csr(const std::int64_t* indptr, const std::int64_t* indices, const double* data,
                                  std::size_t rows, std::size_t cols, double alpha) {
    if (alpha < 0.0 || alpha > 1.0 || !std::isfinite(alpha)) {
        throw std::invalid_argument("alpha must be between 0 and 1");
    }
    std::vector<double> row_sums(rows, 0.0);
    std::vector<double> col_sums(cols, 0.0);
    double total = 0.0;
    double sum_p_sq = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
        const auto beg = indptr[r];
        const auto end = indptr[r + 1];
        for (auto k = beg; k < end; ++k) {
            const double p = data[k];
            const std::size_t c = static_cast<std::size_t>(indices[k]);
            row_sums[r] += p;
            if (c < cols) col_sums[c] += p;
            total += p;
            sum_p_sq += p * p;
        }
    }
    double sum_a_sq = 0.0;
    for (double a : row_sums) sum_a_sq += a * a;
    double sum_b_sq = 0.0;
    for (double b : col_sums) sum_b_sq += b * b;

    const bool unnormalized_counts = (total > 1.0 + 1e-9);
    const double joint = unnormalized_counts ? (sum_p_sq - total) : sum_p_sq;
    const double row_term = unnormalized_counts ? (sum_a_sq - total) : sum_a_sq;
    const double col_term = unnormalized_counts ? (sum_b_sq - total) : sum_b_sq;

    const double precision = (row_term > 0.0) ? (joint / row_term) : std::numeric_limits<double>::quiet_NaN();
    const double recall = (col_term > 0.0) ? (joint / col_term) : std::numeric_limits<double>::quiet_NaN();
    const double denom = alpha * row_term + (1.0 - alpha) * col_term;
    const double fscore = (denom > 0.0) ? (joint / denom) : std::numeric_limits<double>::quiet_NaN();
    const double error = 1.0 - fscore;
    return {error, precision, recall};
}

// 1D reflect padding index helper matching scipy.ndimage mode='reflect' (d c b a | a b c d | d c b a)
std::size_t reflect_index(std::ptrdiff_t idx, std::size_t len) {
    if (len <= 1) return 0;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    const std::ptrdiff_t period = 2 * n;
    idx %= period;
    if (idx < 0) idx += period;
    return static_cast<std::size_t>(idx < n ? idx : period - 1 - idx);
}

void separable_filter_2d(const double* src, double* dst, std::size_t rows, std::size_t cols,
                         const std::vector<double>& kernel) {
    const std::size_t klen = kernel.size();
    const std::ptrdiff_t half = static_cast<std::ptrdiff_t>(klen / 2);
    const std::size_t n = rows * cols;
    std::unique_ptr<double[]> tmp(new double[n]);
    const int threads = (n >= 8192) ? slimcv::get_num_threads() : 1;
    const double* kptr = kernel.data();

    const std::size_t h_left = std::min<std::size_t>(static_cast<std::size_t>(half), cols);
    const std::size_t h_right = (cols > static_cast<std::size_t>(half)) ? (cols - static_cast<std::size_t>(half)) : 0;

    // Horizontal pass
    slimcv::detail::partition(rows, threads, [&](std::size_t r_beg, std::size_t r_end, std::size_t) {
        for (std::size_t r = r_beg; r < r_end; ++r) {
            const double* srow = src + r * cols;
            double* trow = tmp.get() + r * cols;
            for (std::size_t c = 0; c < h_left; ++c) {
                double acc = 0.0;
                for (std::size_t k = 0; k < klen; ++k) {
                    const std::size_t sc = reflect_index(static_cast<std::ptrdiff_t>(c) + static_cast<std::ptrdiff_t>(k) - half, cols);
                    acc += srow[sc] * kptr[k];
                }
                trow[c] = acc;
            }
            for (std::size_t c = h_left; c < h_right; ++c) {
                const double* base = srow + static_cast<std::ptrdiff_t>(c) - half;
                double acc = 0.0;
                for (std::size_t k = 0; k < klen; ++k) {
                    acc += base[k] * kptr[k];
                }
                trow[c] = acc;
            }
            for (std::size_t c = std::max(h_left, h_right); c < cols; ++c) {
                double acc = 0.0;
                for (std::size_t k = 0; k < klen; ++k) {
                    const std::size_t sc = reflect_index(static_cast<std::ptrdiff_t>(c) + static_cast<std::ptrdiff_t>(k) - half, cols);
                    acc += srow[sc] * kptr[k];
                }
                trow[c] = acc;
            }
        }
    });

    // Vertical pass
    slimcv::detail::partition(rows, threads, [&](std::size_t r_beg, std::size_t r_end, std::size_t) {
        std::vector<const double*> row_ptrs(klen);
        for (std::size_t r = r_beg; r < r_end; ++r) {
            for (std::size_t k = 0; k < klen; ++k) {
                const std::size_t sr = reflect_index(static_cast<std::ptrdiff_t>(r) + static_cast<std::ptrdiff_t>(k) - half, rows);
                row_ptrs[k] = tmp.get() + sr * cols;
            }
            double* drow = dst + r * cols;
            std::size_t c = 0;
#ifdef __wasm_simd128__
            for (; c + 2 <= cols; c += 2) {
                v128_t acc = wasm_f64x2_splat(0.0);
                for (std::size_t k = 0; k < klen; ++k) {
                    acc = wasm_f64x2_add(acc, wasm_f64x2_mul(wasm_v128_load(row_ptrs[k] + c), wasm_f64x2_splat(kptr[k])));
                }
                wasm_v128_store(drow + c, acc);
            }
#endif
            for (; c < cols; ++c) {
                double acc = 0.0;
                for (std::size_t k = 0; k < klen; ++k) {
                    acc += row_ptrs[k][c] * kptr[k];
                }
                drow[c] = acc;
            }
        }
    });
}

void read_row_as_f64(const WasmInputView& v, std::size_t row, std::size_t cols, double* dst) {
    const std::size_t off = row * cols;
    switch (v.dtype) {
        case WasmDType::Float64:
            std::memcpy(dst, v.as_typed<double>() + off, cols * sizeof(double));
            return;
        case WasmDType::Float32: {
            const float* src = v.as_typed<float>() + off;
            std::size_t c = 0;
#ifdef __wasm_simd128__
            for (; c + 4 <= cols; c += 4) {
                const v128_t vf = wasm_v128_load(src + c);
                wasm_v128_store(dst + c, wasm_f64x2_promote_low_f32x4(vf));
                wasm_v128_store(dst + c + 2, wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(vf, vf, 2, 3, 0, 1)));
            }
#endif
            for (; c < cols; ++c) dst[c] = static_cast<double>(src[c]);
            return;
        }
        case WasmDType::Bool:
        case WasmDType::UInt8: {
            const std::uint8_t* src = v.as_typed<std::uint8_t>() + off;
            std::size_t c = 0;
#ifdef __wasm_simd128__
            const v128_t zero = wasm_i8x16_splat(0);
            for (; c + 4 <= cols; c += 4) {
                const v128_t b = wasm_v128_load32_zero(src + c);
                const v128_t u32 = wasm_i8x16_shuffle(b, zero, 0,16,16,16, 1,16,16,16, 2,16,16,16, 3,16,16,16);
                wasm_v128_store(dst + c, wasm_f64x2_convert_low_i32x4(u32));
                wasm_v128_store(dst + c + 2, wasm_f64x2_convert_low_i32x4(wasm_i32x4_shuffle(u32, u32, 2, 3, 0, 1)));
            }
#endif
            for (; c < cols; ++c) dst[c] = static_cast<double>(src[c]);
            return;
        }
        case WasmDType::Int8: {
            const auto* s = v.as_typed<std::int8_t>() + off;
            for (std::size_t c = 0; c < cols; ++c) dst[c] = static_cast<double>(s[c]);
            return;
        }
        case WasmDType::UInt16: {
            const auto* s = v.as_typed<std::uint16_t>() + off;
            for (std::size_t c = 0; c < cols; ++c) dst[c] = static_cast<double>(s[c]);
            return;
        }
        case WasmDType::Int16: {
            const auto* s = v.as_typed<std::int16_t>() + off;
            for (std::size_t c = 0; c < cols; ++c) dst[c] = static_cast<double>(s[c]);
            return;
        }
        case WasmDType::UInt32: {
            const auto* s = v.as_typed<std::uint32_t>() + off;
            for (std::size_t c = 0; c < cols; ++c) dst[c] = static_cast<double>(s[c]);
            return;
        }
        case WasmDType::Int32: {
            const auto* s = v.as_typed<std::int32_t>() + off;
            for (std::size_t c = 0; c < cols; ++c) dst[c] = static_cast<double>(s[c]);
            return;
        }
        case WasmDType::UInt64: {
            const auto* s = v.as_typed<std::uint64_t>() + off;
            for (std::size_t c = 0; c < cols; ++c) dst[c] = static_cast<double>(s[c]);
            return;
        }
        case WasmDType::Int64: {
            const auto* s = v.as_typed<std::int64_t>() + off;
            for (std::size_t c = 0; c < cols; ++c) dst[c] = static_cast<double>(s[c]);
            return;
        }
        default:
            throw std::invalid_argument("Unsupported dtype for SSIM");
    }
}

double ssim_uniform_fast(const WasmInputView& v0, const WasmInputView& v1,
                         std::size_t rows, std::size_t cols, std::size_t win_size,
                         double cov_norm, double C1, double C2) {
    const std::size_t pad = (win_size - 1) / 2;
    const std::size_t width = cols - 2 * pad;
    const std::size_t height = rows - 2 * pad;
    const double inv_w = 1.0 / static_cast<double>(win_size);
    const bool same_input = v0.ptr == v1.ptr && v0.dtype == v1.dtype;
    const int threads = (rows * cols >= 8192) ? slimcv::get_num_threads() : 1;
    std::vector<double> partials(static_cast<std::size_t>(threads), 0.0);

    const auto run_worker = [&](auto plane_count, std::size_t r_beg,
                                std::size_t r_end, std::size_t wid) {
        if (r_beg == r_end) return;

        constexpr std::size_t n_planes = decltype(plane_count)::value;
        constexpr std::size_t x = 0;
        constexpr std::size_t xx = 1;
        constexpr std::size_t y = n_planes == 2 ? x : 2;
        constexpr std::size_t yy = n_planes == 2 ? xx : 3;
        constexpr std::size_t xy = n_planes == 2 ? xx : 4;

        // Budget the ring, the vertical sums and the current horizontal row together (~112 KB max).
        constexpr std::size_t ring_bytes = 112 * 1024;
        const std::size_t columns_in_budget =
            ring_bytes / sizeof(double) / n_planes / (win_size + 2);
        const std::size_t stride = std::min((width + 3) / 4,
                                            std::max(std::size_t{1}, columns_in_budget / 4)) * 4;
        const std::size_t row_values = n_planes * stride;
        AlignedByteBuffer storage;
        storage.resize((win_size + 2) * row_values * sizeof(double));
        double* const ring = reinterpret_cast<double*>(storage.data());
        double* const vertical = ring + win_size * row_values;
        double* const horizontal = vertical + row_values;

        const std::size_t first_output_row = r_beg + win_size - 1;
        const std::size_t source_end = r_end + win_size - 1;
        std::unique_ptr<double[]> carry;
        if (width > stride) {
            carry.reset(new double[(source_end - r_beg) * n_planes]);
        }

        std::unique_ptr<double[]> rx_buf;
        std::unique_ptr<double[]> ry_buf;
        if (v0.dtype != WasmDType::Float64) rx_buf.reset(new double[cols]);
        if constexpr (n_planes == 5) {
            if (v1.dtype != WasmDType::Float64) ry_buf.reset(new double[cols]);
        }

        double total = 0.0;
#ifdef __wasm_simd128__
        const v128_t v_inv_w = wasm_f64x2_splat(inv_w);
        const v128_t v_cov = wasm_f64x2_splat(cov_norm);
        const v128_t v_c1 = wasm_f64x2_splat(C1);
        const v128_t v_c2 = wasm_f64x2_splat(C2);
        const v128_t v_two = wasm_f64x2_splat(2.0);
        const v128_t min_denominator = wasm_f64x2_splat(1e-100);
        const v128_t max_denominator = wasm_f64x2_splat(1e100);
        v128_t v_acc = wasm_f64x2_splat(0.0);

        const auto prefix_pair = [](double sum, v128_t delta) {
            const v128_t base = wasm_f64x2_splat(sum);
            const v128_t first = wasm_f64x2_add(base, delta);
            // Lane 1 starts at the updated lane 0, preserving the rolling addition order.
            return wasm_f64x2_add(wasm_i64x2_shuffle(base, first, 0, 2), delta);
        };

        struct FractionPair {
            v128_t numerator;
            v128_t denominator;
        };
#endif

        for (std::size_t start = 0; start < width; start += stride) {
            const std::size_t count = std::min(stride, width - start);
            std::memset(vertical, 0, row_values * sizeof(double));
            std::size_t slot = 0;

            for (std::size_t r = r_beg; r < source_end; ++r) {
                const double* rx;
                if (rx_buf) {
                    read_row_as_f64(v0, r, cols, rx_buf.get());
                    rx = rx_buf.get();
                } else {
                    rx = v0.as_typed<double>() + r * cols;
                }
                const double* ry = rx;
                if constexpr (n_planes == 5) {
                    if (ry_buf) {
                        read_row_as_f64(v1, r, cols, ry_buf.get());
                        ry = ry_buf.get();
                    } else {
                        ry = v1.as_typed<double>() + r * cols;
                    }
                }

                const auto moments = [&](std::size_t c, double (&values)[n_planes]) {
                    const double a = rx[c];
                    values[x] = a;
                    values[xx] = a * a;
                    if constexpr (n_planes == 5) {
                        const double b = ry[c];
                        values[y] = b;
                        values[yy] = b * b;
                        values[xy] = a * b;
                    }
                };
#ifdef __wasm_simd128__
                const auto moments_pair = [&](std::size_t c, v128_t (&values)[n_planes]) {
                    const v128_t a = wasm_v128_load(rx + c);
                    values[x] = a;
                    values[xx] = wasm_f64x2_mul(a, a);
                    if constexpr (n_planes == 5) {
                        const v128_t b = wasm_v128_load(ry + c);
                        values[y] = b;
                        values[yy] = wasm_f64x2_mul(b, b);
                        values[xy] = wasm_f64x2_mul(a, b);
                    }
                };
#endif

                double sums[n_planes]{};
                std::size_t c = 0;
                if (start == 0) {
                    std::size_t i = 0;
#ifdef __wasm_simd128__
                    for (; i + 2 <= win_size; i += 2) {
                        v128_t values[n_planes];
                        moments_pair(i, values);
                        for (std::size_t p = 0; p < n_planes; ++p) {
                            sums[p] = wasm_f64x2_extract_lane(prefix_pair(sums[p], values[p]), 1);
                        }
                    }
#endif
                    for (; i < win_size; ++i) {
                        double values[n_planes];
                        moments(i, values);
                        for (std::size_t p = 0; p < n_planes; ++p) {
                            sums[p] += values[p];
                        }
                    }
                    for (std::size_t p = 0; p < n_planes; ++p) {
                        horizontal[p * stride] = sums[p] * inv_w;
                    }
                    c = 1;
                } else {
                    const double* const previous = carry.get() + (r - r_beg) * n_planes;
                    for (std::size_t p = 0; p < n_planes; ++p) {
                        sums[p] = previous[p];
                    }
                }

#ifdef __wasm_simd128__
                for (; c + 2 <= count; c += 2) {
                    const std::size_t left = start + c - 1;
                    v128_t entering[n_planes];
                    v128_t leaving[n_planes];
                    moments_pair(left + win_size, entering);
                    moments_pair(left, leaving);
                    for (std::size_t p = 0; p < n_planes; ++p) {
                        const v128_t updated = prefix_pair(
                            sums[p], wasm_f64x2_sub(entering[p], leaving[p]));
                        sums[p] = wasm_f64x2_extract_lane(updated, 1);
                        wasm_v128_store(horizontal + p * stride + c,
                                        wasm_f64x2_mul(updated, v_inv_w));
                    }
                }
#endif
                for (; c < count; ++c) {
                    const std::size_t left = start + c - 1;
                    double entering[n_planes];
                    double leaving[n_planes];
                    moments(left + win_size, entering);
                    moments(left, leaving);
                    for (std::size_t p = 0; p < n_planes; ++p) {
                        sums[p] += entering[p] - leaving[p];
                        horizontal[p * stride + c] = sums[p] * inv_w;
                    }
                }
                if (start + count < width) {
                    double* const next = carry.get() + (r - r_beg) * n_planes;
                    for (std::size_t p = 0; p < n_planes; ++p) {
                        next[p] = sums[p];
                    }
                }

                double* const ring_row = ring + slot * row_values;
                if (++slot == win_size) slot = 0;

                if (r < first_output_row) {
                    for (std::size_t p = 0; p < n_planes; ++p) {
                        const std::size_t offset = p * stride;
                        std::size_t i = 0;
#ifdef __wasm_simd128__
                        for (; i + 2 <= count; i += 2) {
                            const v128_t cur = wasm_v128_load(horizontal + offset + i);
                            const v128_t sum = wasm_v128_load(vertical + offset + i);
                            wasm_v128_store(vertical + offset + i, wasm_f64x2_add(sum, cur));
                            wasm_v128_store(ring_row + offset + i, cur);
                        }
#endif
                        for (; i < count; ++i) {
                            const double cur = horizontal[offset + i];
                            vertical[offset + i] += cur;
                            ring_row[offset + i] = cur;
                        }
                    }
                    continue;
                }

                const bool replace = r > first_output_row;
                c = 0;
#ifdef __wasm_simd128__
                const auto update_and_evaluate_pair = [&](std::size_t i) {
                    v128_t means[n_planes];
                    for (std::size_t p = 0; p < n_planes; ++p) {
                        const std::size_t offset = p * stride + i;
                        const v128_t cur = wasm_v128_load(horizontal + offset);
                        const v128_t delta = replace
                            ? wasm_f64x2_sub(cur, wasm_v128_load(ring_row + offset))
                            : cur;
                        const v128_t sum = wasm_f64x2_add(
                            wasm_v128_load(vertical + offset), delta);
                        wasm_v128_store(vertical + offset, sum);
                        wasm_v128_store(ring_row + offset, cur);
                        means[p] = wasm_f64x2_mul(sum, v_inv_w);
                    }

                    const v128_t ux2 = wasm_f64x2_mul(means[x], means[x]);
                    const v128_t uy2 = wasm_f64x2_mul(means[y], means[y]);
                    const v128_t uxuy = wasm_f64x2_mul(means[x], means[y]);
                    const v128_t vx = wasm_f64x2_mul(v_cov, wasm_f64x2_sub(means[xx], ux2));
                    const v128_t vy = wasm_f64x2_mul(v_cov, wasm_f64x2_sub(means[yy], uy2));
                    const v128_t vxy = wasm_f64x2_mul(v_cov, wasm_f64x2_sub(means[xy], uxuy));
                    const v128_t a1 = wasm_f64x2_add(wasm_f64x2_mul(v_two, uxuy), v_c1);
                    const v128_t a2 = wasm_f64x2_add(wasm_f64x2_mul(v_two, vxy), v_c2);
                    const v128_t b1 = wasm_f64x2_add(wasm_f64x2_add(ux2, uy2), v_c1);
                    const v128_t b2 = wasm_f64x2_add(wasm_f64x2_add(vx, vy), v_c2);
                    return FractionPair{wasm_f64x2_mul(a1, a2), wasm_f64x2_mul(b1, b2)};
                };

                for (; c + 4 <= count; c += 4) {
                    const FractionPair first = update_and_evaluate_pair(c);
                    const FractionPair second = update_and_evaluate_pair(c + 2);
                    const v128_t min_d = wasm_f64x2_min(first.denominator, second.denominator);
                    const v128_t max_d = wasm_f64x2_max(first.denominator, second.denominator);
                    if (wasm_i64x2_all_true(wasm_v128_and(
                            wasm_f64x2_gt(min_d, min_denominator),
                            wasm_f64x2_lt(max_d, max_denominator)))) {
                        const v128_t pair_products = wasm_f64x2_mul(
                            first.denominator, second.denominator);
                        const double product = wasm_f64x2_extract_lane(pair_products, 0)
                                             * wasm_f64x2_extract_lane(pair_products, 1);
                        // The individual bounds still allow the four-way product to overflow or underflow.
                        if (product >= 1e-300 && product <= 1e300) {
                            const v128_t inv_prod = wasm_f64x2_splat(1.0 / product);
                            const v128_t inv_pairs = wasm_f64x2_mul(
                                wasm_i64x2_shuffle(pair_products, pair_products, 1, 0), inv_prod);
                            const v128_t inv_first = wasm_f64x2_mul(second.denominator, inv_pairs);
                            const v128_t inv_second = wasm_f64x2_mul(first.denominator, inv_pairs);
                            v_acc = wasm_f64x2_add(v_acc, wasm_f64x2_mul(first.numerator, inv_first));
                            v_acc = wasm_f64x2_add(v_acc, wasm_f64x2_mul(second.numerator, inv_second));
                            continue;
                        }
                    }
                    v_acc = wasm_f64x2_add(v_acc, wasm_f64x2_div(first.numerator, first.denominator));
                    v_acc = wasm_f64x2_add(v_acc, wasm_f64x2_div(second.numerator, second.denominator));
                }
                if (c + 2 <= count) {
                    const FractionPair tail = update_and_evaluate_pair(c);
                    v_acc = wasm_f64x2_add(v_acc, wasm_f64x2_div(tail.numerator, tail.denominator));
                    c += 2;
                }
#endif
                for (; c < count; ++c) {
                    double means[n_planes];
                    for (std::size_t p = 0; p < n_planes; ++p) {
                        const std::size_t offset = p * stride + c;
                        const double cur = horizontal[offset];
                        vertical[offset] += replace ? cur - ring_row[offset] : cur;
                        ring_row[offset] = cur;
                        means[p] = vertical[offset] * inv_w;
                    }

                    const double ux = means[x];
                    const double uy = means[y];
                    const double vx = cov_norm * (means[xx] - ux * ux);
                    const double vy = cov_norm * (means[yy] - uy * uy);
                    const double vxy = cov_norm * (means[xy] - ux * uy);
                    const double a1 = 2.0 * ux * uy + C1;
                    const double a2 = 2.0 * vxy + C2;
                    const double b1 = ux * ux + uy * uy + C1;
                    const double b2 = vx + vy + C2;
                    total += (a1 * a2) / (b1 * b2);
                }
            }
        }
#ifdef __wasm_simd128__
        total += wasm_f64x2_extract_lane(v_acc, 0) + wasm_f64x2_extract_lane(v_acc, 1);
#endif
        partials[wid] = total;
    };

    slimcv::detail::partition(height, threads, [&](std::size_t r_beg, std::size_t r_end, std::size_t wid) {
        if (same_input) {
            run_worker(std::integral_constant<std::size_t, 2>{}, r_beg, r_end, wid);
        } else {
            run_worker(std::integral_constant<std::size_t, 5>{}, r_beg, r_end, wid);
        }
    });

    double sum_s = 0.0;
    for (double p : partials) sum_s += p;
    return sum_s / static_cast<double>(height * width);
}

std::vector<double> make_gaussian_kernel_1d(double sigma, std::size_t win_size) {
    const std::ptrdiff_t half = static_cast<std::ptrdiff_t>(win_size / 2);
    std::vector<double> k(win_size);
    double sum = 0.0;
    const double s2 = 2.0 * sigma * sigma;
    for (std::size_t i = 0; i < win_size; ++i) {
        const double d = static_cast<double>(static_cast<std::ptrdiff_t>(i) - half);
        k[i] = std::exp(-(d * d) / s2);
        sum += k[i];
    }
    for (double& v : k) v /= sum;
    return k;
}

std::vector<double> make_uniform_kernel_1d(std::size_t win_size) {
    return std::vector<double>(win_size, 1.0 / static_cast<double>(win_size));
}

} // namespace

double mean_squared_error(std::uintptr_t p0, int dt0, const std::vector<double>& sh0,
                          std::uintptr_t p1, int dt1, const std::vector<double>& sh1) {
    auto v0 = WasmInputView::from_wasm_heap(p0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(p1, dt1, sh1);
    if (v0.shape != v1.shape) {
        throw std::invalid_argument("Input images must have the same dimensions.");
    }
    if (is_complex(v0.dtype) || is_complex(v1.dtype)) {
        throw std::invalid_argument("complex valued input is not supported");
    }
    if (v0.n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const bool single = (v0.dtype == WasmDType::Float32 && v1.dtype == WasmDType::Float32);
    const auto mv0 = make_metric_view(v0, true);
    const auto mv1 = make_metric_view(v1, true);
    const auto sums = slimcv::metric_sums(mv0, mv1, single, MetricNormalization::none);
    return sums.error / static_cast<double>(v0.n);
}

double normalized_root_mse(std::uintptr_t p0, int dt0, const std::vector<double>& sh0,
                           std::uintptr_t p1, int dt1, const std::vector<double>& sh1,
                           const std::string& normalization) {
    auto v0 = WasmInputView::from_wasm_heap(p0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(p1, dt1, sh1);
    if (v0.shape != v1.shape) {
        throw std::invalid_argument("Input images must have the same dimensions.");
    }
    if (is_complex(v0.dtype) || is_complex(v1.dtype)) {
        throw std::invalid_argument("complex valued input is not supported");
    }
    std::string norm_lower = normalization;
    for (char& c : norm_lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    MetricNormalization mode;
    if (norm_lower == "euclidean") mode = MetricNormalization::euclidean;
    else if (norm_lower == "mean") mode = MetricNormalization::mean;
    else if (norm_lower == "min-max") mode = MetricNormalization::min_max;
    else throw std::invalid_argument("Unsupported norm_type");

    if (v0.n == 0) {
        if (mode == MetricNormalization::min_max) {
            throw std::invalid_argument("zero-size array to reduction operation maximum which has no identity");
        }
        return std::numeric_limits<double>::quiet_NaN();
    }
    const bool single = (v0.dtype == WasmDType::Float32 && v1.dtype == WasmDType::Float32);
    const auto mv0 = make_metric_view(v0, true);
    const auto mv1 = make_metric_view(v1, true);
    const auto sums = slimcv::metric_sums(mv0, mv1, single, mode);
    const double mse = sums.error / static_cast<double>(v0.n);
    const double rmse = std::sqrt(mse);
    double denom = 1.0;
    if (mode == MetricNormalization::euclidean) {
        denom = std::sqrt(sums.energy / static_cast<double>(v0.n));
    } else if (mode == MetricNormalization::mean) {
        denom = sums.mean / static_cast<double>(v0.n);
    } else {
        denom = sums.high - sums.low;
    }
    return rmse / denom;
}

double peak_signal_noise_ratio(std::uintptr_t p0, int dt0, const std::vector<double>& sh0,
                               std::uintptr_t p1, int dt1, const std::vector<double>& sh1,
                               bool has_data_range, double data_range) {
    auto v0 = WasmInputView::from_wasm_heap(p0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(p1, dt1, sh1);
    if (v0.shape != v1.shape) {
        throw std::invalid_argument("Input images must have the same dimensions.");
    }
    if (is_complex(v0.dtype) || is_complex(v1.dtype)) {
        throw std::invalid_argument("complex valued input is not supported");
    }
    double dr = data_range;
    if (!has_data_range) {
        if (v0.n == 0) {
            throw std::invalid_argument("zero-size array to reduction operation minimum which has no identity");
        }
        const auto mv0 = make_metric_view(v0, true);
        const auto mv1 = make_metric_view(v1, true);
        const auto sums = slimcv::metric_sums(mv0, mv1, false, MetricNormalization::min_max);
        const auto limits = slimcv::wasm::real_dtype_bounds(v0.dtype);
        if (sums.high > limits.second || sums.low < limits.first) {
            throw std::invalid_argument(
                "image_true has intensity values outside the range expected for its data type. Please manually specify the data_range.");
        }
        dr = (sums.low >= 0.0) ? limits.second : (limits.second - limits.first);
    }
    const double mse = mean_squared_error(p0, dt0, sh0, p1, dt1, sh1);
    return 10.0 * std::log10((dr * dr) / mse);
}

double normalized_mutual_information(std::uintptr_t p0, int dt0, const std::vector<double>& sh0,
                                     std::uintptr_t p1, int dt1, const std::vector<double>& sh1,
                                     int bins0, int bins1) {
    auto v0 = WasmInputView::from_wasm_heap(p0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(p1, dt1, sh1);
    if (v0.shape.size() != v1.shape.size()) {
        throw std::invalid_argument("NMI requires images of same number of dimensions.");
    }
    if (bins0 < 1 || bins1 < 1) {
        throw std::invalid_argument("NMI bins must be positive");
    }
    const auto mv0 = make_metric_view(v0, true);
    const auto mv1 = make_metric_view(v1, true);
    const auto prep = slimcv::nmi_prepare(mv0, mv1);
    if (!prep.admitted) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    auto make_edges = [](double lo, double hi, std::size_t bins, std::vector<double>& edges, std::vector<double>& widths) {
        if (lo == hi) {
            lo -= 0.5;
            hi += 0.5;
        }
        edges.resize(bins + 1);
        widths.resize(bins);
        for (std::size_t i = 0; i <= bins; ++i) {
            edges[i] = lo + (hi - lo) * (static_cast<double>(i) / static_cast<double>(bins));
        }
        for (std::size_t i = 0; i < bins; ++i) {
            widths[i] = edges[i + 1] - edges[i];
        }
    };
    std::vector<double> edges0, widths0, edges1, widths1;
    make_edges(prep.bounds[0], prep.bounds[1], static_cast<std::size_t>(bins0), edges0, widths0);
    make_edges(prep.bounds[2], prep.bounds[3], static_cast<std::size_t>(bins1), edges1, widths1);

    const auto stats = slimcv::nmi_statistics(mv0, mv1, edges0, edges1, widths0, widths1);
    if (stats.admitted) {
        return (stats.entropy[0] + stats.entropy[1]) / stats.entropy[2];
    }
    if (!stats.counts.empty()) {
        return nmi_entropy_from_counts(stats.counts, static_cast<std::size_t>(bins0),
                                       static_cast<std::size_t>(bins1), widths0, widths1);
    }
    return std::numeric_limits<double>::quiet_NaN();
}

double hausdorff_distance(std::uintptr_t p0, int dt0, const std::vector<double>& sh0,
                          std::uintptr_t p1, int dt1, const std::vector<double>& sh1,
                          bool modified) {
    auto v0 = WasmInputView::from_wasm_heap(p0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(p1, dt1, sh1);
    if (v0.shape.size() != v1.shape.size() || v0.shape.empty()) {
        throw std::invalid_argument("Hausdorff requires matching non-scalar mask ranks");
    }
    const MaskBytesView b0(v0);
    const MaskBytesView b1(v1);
    if (v0.shape.size() <= 4) {
        HausdorffMask m0{b0.data(), {}}, m1{b1.data(), {}};
        for (std::size_t a = 0; a < v0.shape.size(); ++a) {
            m0.shape[a] = v0.shape[a];
            m1.shape[a] = v1.shape[a];
        }
        HausdorffResult res;
        const auto op = modified ? HausdorffOperation::modified : HausdorffOperation::standard;
        if (slimcv::hausdorff(m0, m1, v0.shape.size(), op, res)) {
            return res.distance;
        }
    }

    // Fallback for >256 foreground points, >262144 bytes, or rank > 4
    const auto pts0 = extract_mask_points(b0.data(), v0.shape);
    const auto pts1 = extract_mask_points(b1.data(), v1.shape);
    if (pts0.empty() && pts1.empty()) return 0.0;
    if (pts0.empty() || pts1.empty()) return std::numeric_limits<double>::infinity();
    const std::size_t rank = v0.shape.size();
    auto sq_dist = [&](const std::vector<int>& a, const std::vector<int>& b) {
        double s = 0.0;
        for (std::size_t k = 0; k < rank; ++k) {
            const double d = static_cast<double>(a[k] - b[k]);
            s += d * d;
        }
        return s;
    };
    auto directed = [&](const std::vector<std::vector<int>>& src, const std::vector<std::vector<int>>& dst) {
        double agg = 0.0;
        for (const auto& p : src) {
            double best = std::numeric_limits<double>::infinity();
            for (const auto& q : dst) {
                best = std::min(best, sq_dist(p, q));
            }
            const double d = std::sqrt(best);
            if (modified) agg += d;
            else agg = std::max(agg, d);
        }
        return modified ? (agg / static_cast<double>(src.size())) : agg;
    };
    return std::max(directed(pts0, pts1), directed(pts1, pts0));
}

std::vector<WasmArray> hausdorff_pair(std::uintptr_t p0, int dt0, const std::vector<double>& sh0,
                                      std::uintptr_t p1, int dt1, const std::vector<double>& sh1) {
    auto v0 = WasmInputView::from_wasm_heap(p0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(p1, dt1, sh1);
    if (v0.shape.size() != v1.shape.size() || v0.shape.empty()) {
        throw std::invalid_argument("Hausdorff requires matching non-scalar mask ranks");
    }
    const std::size_t rank = v0.shape.size();
    const MaskBytesView b0(v0);
    const MaskBytesView b1(v1);
    if (rank <= 4) {
        HausdorffMask m0{b0.data(), {}}, m1{b1.data(), {}};
        for (std::size_t a = 0; a < rank; ++a) {
            m0.shape[a] = v0.shape[a];
            m1.shape[a] = v1.shape[a];
        }
        HausdorffResult res;
        if (slimcv::hausdorff(m0, m1, rank, HausdorffOperation::pair, res)) {
            if (!res.count[0] || !res.count[1]) {
                return {WasmArray::create<std::int32_t>({0}), WasmArray::create<std::int32_t>({0})};
            }
            WasmArray c0 = WasmArray::create<std::int32_t>({rank});
            WasmArray c1 = WasmArray::create<std::int32_t>({rank});
            for (std::size_t a = 0; a < rank; ++a) {
                c0.mut_ptr<std::int32_t>()[a] = res.points[0][res.attaining[0]][a];
                c1.mut_ptr<std::int32_t>()[a] = res.points[1][res.attaining[1]][a];
            }
            return {std::move(c0), std::move(c1)};
        }
    }

    const auto pts0 = extract_mask_points(b0.data(), v0.shape);
    const auto pts1 = extract_mask_points(b1.data(), v1.shape);
    if (pts0.empty() || pts1.empty()) {
        return {WasmArray::create<std::int32_t>({0}), WasmArray::create<std::int32_t>({0})};
    }
    double best_d = -1.0;
    std::size_t best_i = 0, best_j = 0;
    auto eval = [&](const std::vector<std::vector<int>>& src, const std::vector<std::vector<int>>& dst, bool swap_ij) {
        for (std::size_t i = 0; i < src.size(); ++i) {
            double nn_sq = std::numeric_limits<double>::infinity();
            std::size_t nn_j = 0;
            for (std::size_t j = 0; j < dst.size(); ++j) {
                double s = 0.0;
                for (std::size_t k = 0; k < rank; ++k) {
                    const double d = static_cast<double>(src[i][k] - dst[j][k]);
                    s += d * d;
                }
                if (s < nn_sq) {
                    nn_sq = s;
                    nn_j = j;
                }
            }
            if (nn_sq > best_d) {
                best_d = nn_sq;
                if (!swap_ij) { best_i = i; best_j = nn_j; }
                else { best_i = nn_j; best_j = i; }
            }
        }
    };
    eval(pts0, pts1, false);
    eval(pts1, pts0, true);
    WasmArray c0 = WasmArray::create<std::int32_t>({rank});
    WasmArray c1 = WasmArray::create<std::int32_t>({rank});
    for (std::size_t a = 0; a < rank; ++a) {
        c0.mut_ptr<std::int32_t>()[a] = pts0[best_i][a];
        c1.mut_ptr<std::int32_t>()[a] = pts1[best_j][a];
    }
    return {std::move(c0), std::move(c1)};
}

std::vector<WasmArray> structural_similarity(
    std::uintptr_t p0, int dt0, const std::vector<double>& sh0,
    std::uintptr_t p1, int dt1, const std::vector<double>& sh1,
    int win_size_arg, bool has_data_range, double data_range_arg,
    bool gaussian_weights, bool use_sample_covariance,
    double k1, double k2, double sigma, bool need_grad, bool need_full) {
    auto v0 = WasmInputView::from_wasm_heap(p0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(p1, dt1, sh1);
    if (v0.shape != v1.shape) {
        throw std::invalid_argument("Input images must have the same dimensions.");
    }
    const auto& shape = v0.shape;
    if (shape.empty() || shape.size() > 4) {
        throw std::invalid_argument("structural_similarity expects 1 to 4 spatial dimensions");
    }
    const std::size_t win_size = (win_size_arg > 0)
        ? static_cast<std::size_t>(win_size_arg)
        : (gaussian_weights ? static_cast<std::size_t>(2 * static_cast<int>(3.5 * sigma + 0.5) + 1) : 7);

    if (win_size % 2 != 1) {
        throw std::invalid_argument("Window size must be odd.");
    }
    if (std::any_of(shape.begin(), shape.end(), [win_size](auto length) { return length < win_size; })) {
        throw std::invalid_argument("win_size exceeds image extent.");
    }
    if (k1 < 0.0 || k2 < 0.0 || sigma <= 0.0) {
        throw std::invalid_argument("K1, K2 must be nonnegative and sigma must be positive.");
    }

    double data_range = data_range_arg;
    if (!has_data_range) {
        const auto l0 = slimcv::wasm::real_dtype_bounds(v0.dtype);
        data_range = l0.second - l0.first;
    }

    double window_volume = 1.0;
    std::size_t crop_count = 1;
    for (auto length : shape) {
        window_volume *= static_cast<double>(win_size);
        crop_count *= length - win_size + 1;
    }
    const double cov_norm = use_sample_covariance ? window_volume / (window_volume - 1.0) : 1.0;
    const double C1 = (k1 * data_range) * (k1 * data_range);
    const double C2 = (k2 * data_range) * (k2 * data_range);
    const auto score_result = [](double value) {
        std::vector<WasmArray> result;
        result.emplace_back(WasmDType::Float64, std::vector<std::size_t>{1});
        result.front().mut_ptr<double>()[0] = value;
        return result;
    };
    const bool uniform_score = !gaussian_weights && !need_grad && !need_full && win_size >= 3;
    if (uniform_score && shape.size() == 2) {
        return score_result(ssim_uniform_fast(v0, v1, shape[0], shape[1], win_size, cov_norm, C1, C2));
    }

    // This API computes in double for all input types, including float32.
    const std::size_t n = v0.n;
    const auto x = view_as_const<double>(v0);
    const bool same = v0.ptr == v1.ptr && v0.dtype == v1.dtype;
    const auto other = same ? ConstTypedView<double>{} : view_as_const<double>(v1);
    const auto& y = same ? x : other;
    if (uniform_score && win_size <= 255 && k1 == 0.01 && k2 == 0.03) {
        double score;
        if (structural_similarity_score(x.data(), y.data(), PixelType::float64, shape, win_size,
                                        data_range, use_sample_covariance, score))
            return score_result(score);
    }

    // Keep the original horizontal-then-vertical 2D kernel. On other ranks,
    // use rolling sums for uniform windows and the native symmetric filter
    // for Gaussian weights or values outside the rolling kernel's FP domain.
    std::vector<double> kernel;
    if (gaussian_weights) kernel = make_gaussian_kernel_1d(sigma, win_size);
    else if (shape.size() == 2) kernel = make_uniform_kernel_1d(win_size);
    std::unique_ptr<double[]> scratch;
    if (!gaussian_weights && shape.size() > 2) scratch.reset(new double[n]);
    const int workers = detail::active_workers(n);
    const auto mean = [&](const double* src, double* dst) {
        if (shape.size() == 2) {
            separable_filter_2d(src, dst, shape[0], shape[1], kernel);
            return;
        }
        if (!gaussian_weights && detail::uniform_filter_axes_into(
                src, dst, scratch.get(), n, shape, win_size, workers)) return;
        if (kernel.empty()) kernel = make_uniform_kernel_1d(win_size);
        gaussian_nd_uniform_into(src, dst, PixelType::float64, PixelType::float64,
                                 shape.data(), shape.size(), kernel.data(), kernel.size(),
                                 GaussianBorder::reflect, 0., true);
    };

    std::unique_ptr<double[]> ux(new double[n]), uy(new double[n]), uxx(new double[n]),
        uyy(new double[n]), uxy(new double[n]), product(new double[n]);
    mean(x.data(), ux.get());
    mean(y.data(), uy.get());
    const auto mean_product = [&](const double* a, const double* b, double* output) {
        for (std::size_t i = 0; i < n; ++i) product[i] = a[i] * b[i];
        mean(product.get(), output);
    };
    mean_product(x.data(), x.data(), uxx.get());
    mean_product(y.data(), y.data(), uyy.get());
    mean_product(x.data(), y.data(), uxy.get());

    WasmArray full_arr;
    if (need_full) full_arr = WasmArray::create<double>(shape);
    double* const map = need_full ? full_arr.mut_ptr<double>() : nullptr;
    const double inv_m = 1.0 / static_cast<double>(crop_count);
    double sum_s = 0.0;
    // The gradient is with respect to the cropped score. Reuse the second
    // moments for its three weight fields and zero them outside the crop.
    const auto evaluate = [&](std::size_t begin, std::size_t end, bool interior) {
        if (interior || need_full) {
            for (auto i = begin; i < end; ++i) {
                const double vx = cov_norm * (uxx[i] - ux[i] * ux[i]);
                const double vy = cov_norm * (uyy[i] - uy[i] * uy[i]);
                const double vxy = cov_norm * (uxy[i] - ux[i] * uy[i]);
                const double a1 = 2.0 * ux[i] * uy[i] + C1;
                const double a2 = 2.0 * vxy + C2;
                const double b1 = ux[i] * ux[i] + uy[i] * uy[i] + C1;
                const double b2 = vx + vy + C2;
                const double d = b1 * b2;
                const double s = (a1 * a2) / d;
                if (map) map[i] = s;
                if (interior) sum_s += s;
                if (need_grad && interior) {
                    const double sb2 = s / b2;
                    uxx[i] = inv_m * (2.0 * cov_norm * (a1 / d));
                    uyy[i] = inv_m * (-cov_norm * sb2);
                    uxy[i] = inv_m * 2.0 * ((ux[i] * a2 - cov_norm * ux[i] * a1) / d -
                                            (uy[i] * s) / b1 + cov_norm * uy[i] * sb2);
                }
            }
        }
        if (need_grad && !interior) {
            std::fill(uxx.get() + begin, uxx.get() + end, 0.0);
            std::fill(uyy.get() + begin, uyy.get() + end, 0.0);
            std::fill(uxy.get() + begin, uxy.get() + end, 0.0);
        }
    };
    const auto pad = win_size / 2;
    std::size_t cursor = 0;
    detail::for_each_window_row(shape, pad, pad, [&](std::size_t begin, std::size_t end) {
        evaluate(cursor, begin, false);
        evaluate(begin, end, true);
        cursor = end;
    });
    evaluate(cursor, n, false);

    auto out = score_result(sum_s / static_cast<double>(crop_count));
    if (need_grad) {
        mean(uxx.get(), ux.get());
        mean(uyy.get(), uy.get());
        mean(uxy.get(), product.get());
        WasmArray grad = WasmArray::create<double>(shape);
        double* gptr = grad.mut_ptr<double>();
        for (std::size_t i = 0; i < n; ++i)
            gptr[i] = x[i] * ux[i] + 2.0 * y[i] * uy[i] + product[i];
        out.push_back(std::move(grad));
    }
    if (need_full) out.push_back(std::move(full_arr));
    return out;
}

std::vector<WasmArray> contingency_table(std::uintptr_t p0, int dt0, const std::vector<double>& sh0,
                                         std::uintptr_t p1, int dt1, const std::vector<double>& sh1,
                                         const std::vector<double>& ignored_js, bool normalize) {
    auto v0 = WasmInputView::from_wasm_heap(p0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(p1, dt1, sh1);
    if (v0.n != v1.n) {
        throw std::invalid_argument("contingency_table inputs must have the same number of elements");
    }
    std::vector<std::int64_t> ignored;
    ignored.reserve(ignored_js.size());
    for (double val : ignored_js) {
        ignored.push_back(static_cast<std::int64_t>(val));
    }
    const auto truth = view_as_const<std::int64_t>(v0);
    const auto test = view_as_const<std::int64_t>(v1);

    detail::LabelPairCsr csr;
    bool ok = false;
    if (is_integer_or_bool(v0.dtype) && is_integer_or_bool(v1.dtype) && v0.n > 0) {
        detail::LabelPairInput input{
            truth.data(), test.data(), v0.n,
            ignored.empty() ? nullptr : ignored.data(), ignored.size(), normalize
        };
        ok = detail::label_pair_counts(input, csr, 0);
    }
    if (!ok) {
        csr = build_csr_fallback(truth.data(), test.data(), v0.n, ignored, normalize, CsrCoordinates::original);
    }

    WasmArray shape_arr = WasmArray::from_vector(
        std::vector<std::int32_t>{static_cast<std::int32_t>(csr.rows), static_cast<std::int32_t>(csr.columns)}, {2});
    WasmArray indptr = WasmArray::create<std::int32_t>({csr.indptr.size()});
    for (std::size_t i = 0; i < csr.indptr.size(); ++i) {
        indptr.mut_ptr<std::int32_t>()[i] = static_cast<std::int32_t>(csr.indptr[i]);
    }
    WasmArray indices = WasmArray::create<std::int32_t>({csr.indices.size()});
    for (std::size_t i = 0; i < csr.indices.size(); ++i) {
        indices.mut_ptr<std::int32_t>()[i] = static_cast<std::int32_t>(csr.indices[i]);
    }
    WasmArray data = WasmArray::from_vector(csr.data, {csr.data.size()});
    return {std::move(shape_arr), std::move(indptr), std::move(indices), std::move(data)};
}

std::vector<double> adapted_rand_error_from_images(
    std::uintptr_t p0, int dt0, const std::vector<double>& sh0,
    std::uintptr_t p1, int dt1, const std::vector<double>& sh1,
    const std::vector<double>& ignored_js, double alpha) {
    auto v0 = WasmInputView::from_wasm_heap(p0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(p1, dt1, sh1);
    if (v0.shape != v1.shape) {
        throw std::invalid_argument("Input images must have the same dimensions.");
    }
    std::vector<std::int64_t> ignored;
    ignored.reserve(ignored_js.size());
    for (double val : ignored_js) ignored.push_back(static_cast<std::int64_t>(val));

    const auto truth = view_as_const<std::int64_t>(v0);
    const auto test = view_as_const<std::int64_t>(v1);

    if (is_integer_or_bool(v0.dtype) && is_integer_or_bool(v1.dtype) && v0.n > 0) {
        detail::LabelPairInput input{
            truth.data(), test.data(), v0.n,
            ignored.empty() ? nullptr : ignored.data(), ignored.size(), false
        };
        detail::LabelPairRandTerms terms;
        if (detail::label_pair_rand_terms(input, terms, 0)) {
            if (alpha < 0.0 || alpha > 1.0 || !std::isfinite(alpha)) {
                throw std::invalid_argument("alpha must be between 0 and 1");
            }
            detail::LabelPairScalar64 prec_s, rec_s, f_s, err_s;
            if (detail::label_pair_rand_divide(terms.joint, terms.row, prec_s) &&
                detail::label_pair_rand_divide(terms.joint, terms.column, rec_s) &&
                detail::label_pair_rand_fscore(terms, alpha, f_s) &&
                detail::label_pair_rand_error(f_s.bits, err_s)) {
                double err = 0, prec = 0, rec = 0;
                std::memcpy(&err, &err_s.bits, sizeof(double));
                std::memcpy(&prec, &prec_s.bits, sizeof(double));
                std::memcpy(&rec, &rec_s.bits, sizeof(double));
                return {err, prec, rec};
            }
        }
    }

    const auto csr = build_csr_fallback(truth.data(), test.data(), v0.n, ignored, false, CsrCoordinates::compact);
    return rand_from_csr(csr.indptr.data(), csr.indices.data(), csr.data.data(), csr.rows, csr.columns, alpha);
}

std::vector<double> adapted_rand_error_from_table(
    std::uintptr_t indptr_p, int indptr_dt, const std::vector<double>& indptr_sh,
    std::uintptr_t indices_p, int indices_dt, const std::vector<double>& indices_sh,
    std::uintptr_t data_p, int data_dt, const std::vector<double>& data_sh,
    int rows, int cols, double alpha) {
    auto ip_v = WasmInputView::from_wasm_heap(indptr_p, indptr_dt, indptr_sh);
    auto idx_v = WasmInputView::from_wasm_heap(indices_p, indices_dt, indices_sh);
    auto d_v = WasmInputView::from_wasm_heap(data_p, data_dt, data_sh);
    const auto indptr = view_as_const<std::int64_t>(ip_v);
    const auto indices = view_as_const<std::int64_t>(idx_v);
    const auto data = view_as_const<double>(d_v);
    return rand_from_csr(indptr.data(), indices.data(), data.data(),
                         static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), alpha);
}

std::vector<double> variation_of_information_from_images(
    std::uintptr_t p0, int dt0, const std::vector<double>& sh0,
    std::uintptr_t p1, int dt1, const std::vector<double>& sh1,
    const std::vector<double>& ignored_js) {
    auto v0 = WasmInputView::from_wasm_heap(p0, dt0, sh0);
    auto v1 = WasmInputView::from_wasm_heap(p1, dt1, sh1);
    if (v0.shape != v1.shape) {
        throw std::invalid_argument("Input images must have the same dimensions.");
    }
    std::vector<std::int64_t> ignored;
    ignored.reserve(ignored_js.size());
    for (double val : ignored_js) ignored.push_back(static_cast<std::int64_t>(val));

    const auto truth = view_as_const<std::int64_t>(v0);
    const auto test = view_as_const<std::int64_t>(v1);

    if (is_integer_or_bool(v0.dtype) && is_integer_or_bool(v1.dtype) && v0.n > 0) {
        detail::LabelPairInput input{
            truth.data(), test.data(), v0.n,
            ignored.empty() ? nullptr : ignored.data(), ignored.size(), true
        };
        VariationInformation vi;
        if (slimcv::variation_of_information(input, vi, 0)) {
            return {vi.values[0], vi.values[1]};
        }
    }

    const auto csr = build_csr_fallback(truth.data(), test.data(), v0.n, ignored, true, CsrCoordinates::compact);
    VariationTableView tv{csr.data.data(), csr.indices.data(), csr.indptr.data(),
                          csr.rows, csr.columns, csr.data.size()};
    VariationInformation vi;
    if (slimcv::variation_of_information(tv, vi, 0)) {
        return {vi.values[0], vi.values[1]};
    }
    throw std::runtime_error("variation_of_information failed");
}

std::vector<double> variation_of_information_from_table(
    std::uintptr_t indptr_p, int indptr_dt, const std::vector<double>& indptr_sh,
    std::uintptr_t indices_p, int indices_dt, const std::vector<double>& indices_sh,
    std::uintptr_t data_p, int data_dt, const std::vector<double>& data_sh,
    int rows, int cols) {
    auto ip_v = WasmInputView::from_wasm_heap(indptr_p, indptr_dt, indptr_sh);
    auto idx_v = WasmInputView::from_wasm_heap(indices_p, indices_dt, indices_sh);
    auto d_v = WasmInputView::from_wasm_heap(data_p, data_dt, data_sh);
    const auto indptr = view_as_const<std::int64_t>(ip_v);
    const auto indices = view_as_const<std::int64_t>(idx_v);
    const auto data = view_as_const<double>(d_v);

    VariationTableView tv{
        data.data(), indices.data(), indptr.data(),
        static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), data.size()
    };
    VariationInformation vi;
    if (!slimcv::variation_of_information(tv, vi, 0)) {
        throw std::invalid_argument("variation_of_information rejected supplied CSR table");
    }
    return {vi.values[0], vi.values[1]};
}

} // namespace slimcv::wasm::metrics

EMSCRIPTEN_BINDINGS(slimcv_metrics) {
    using namespace emscripten;
    using namespace slimcv::wasm::metrics;

    function("metrics_mean_squared_error", &mean_squared_error);
    function("metrics_normalized_root_mse", &normalized_root_mse);
    function("metrics_peak_signal_noise_ratio", &peak_signal_noise_ratio);
    function("metrics_normalized_mutual_information", &normalized_mutual_information);
    function("metrics_hausdorff_distance", &hausdorff_distance);
    function("metrics_hausdorff_pair", &hausdorff_pair);
    function("metrics_structural_similarity", &structural_similarity);
    function("metrics_contingency_table", &contingency_table);
    function("metrics_adapted_rand_error_from_images", &adapted_rand_error_from_images);
    function("metrics_adapted_rand_error_from_table", &adapted_rand_error_from_table);
    function("metrics_variation_of_information_from_images", &variation_of_information_from_images);
    function("metrics_variation_of_information_from_table", &variation_of_information_from_table);
}
