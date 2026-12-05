#include "wasm_capi_detail.hpp"
#include "wasm_common_math.hpp"
#include "wasm_ndarray.hpp"

#include "slimcv/approximate_polygon.hpp"
#include "slimcv/colocalization.hpp"
#include "slimcv/components.hpp"
#include "slimcv/find_contours.hpp"
#include "slimcv/geometric_models.hpp"
#include "slimcv/image.hpp"
#include "slimcv/line_model_nd.hpp"
#include "slimcv/marching_cubes.hpp"
#include "slimcv/pearson.hpp"
#include "slimcv/regionprops_state.hpp"
#include "slimcv/regionprops_table.hpp"
#include "slimcv/sparse.hpp"
#include "slimcv/subdivide_polygon.hpp"
#include "slimcv/symmetric_eigen.hpp"
#include "slimcv/uniform_filter.hpp"

#include "block_reduce_internal.hpp"
#include "coords_internal.hpp"
#include "euler_number.hpp"
#include "inertia_internal.hpp"
#include "mesh_surface_area.hpp"
#include "moments_hu.hpp"
#include "moments_internal.hpp"
#include "moments_normalized.hpp"
#include "perimeter.hpp"
#include "perimeter_crofton.hpp"
#include "polygon.hpp"
#include "resample_detail.hpp"
#include "shannon_entropy.hpp"
#include "spline_detail.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace slimcv::detail {
std::vector<std::ptrdiff_t> shannon_sorted_counts(
    const void* data, std::size_t size, PixelType type, int workers);
}

namespace slimcv::wasm::measure {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

std::vector<std::size_t> c_byte_strides(const std::vector<std::size_t>& shape, std::size_t itemsize) {
    std::vector<std::size_t> strides(shape.size(), itemsize);
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = itemsize;
        itemsize *= shape[i];
    }
    return strides;
}

struct MandersMask {
    MandersMask(std::uintptr_t ptr, int dtype, const std::vector<double>& shape,
                const std::vector<std::size_t>& image_shape) {
        if (ptr == 0) return;
        const auto view = WasmInputView::from_wasm_heap(ptr, dtype, shape);
        if (view.shape != image_shape) throw std::invalid_argument("Input images must have the same dimensions.");
        if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
            borrowed = view.as_typed<std::uint8_t>();
        } else {
            converted = view_as_const<std::uint8_t>(view);
        }
    }

    const std::uint8_t* data() const { return borrowed ? borrowed : converted.data(); }

private:
    const std::uint8_t* borrowed = nullptr;
    ConstTypedView<std::uint8_t> converted;
};

ColocType to_coloc_type(WasmDType dt) {
    switch (dt) {
        case WasmDType::Bool: return ColocType::boolean;
        case WasmDType::UInt8: return ColocType::uint8;
        case WasmDType::Int8: return ColocType::int8;
        case WasmDType::UInt16: return ColocType::uint16;
        case WasmDType::Int16: return ColocType::int16;
        case WasmDType::UInt32: return ColocType::uint32;
        case WasmDType::Int32: return ColocType::int32;
        case WasmDType::UInt64: return ColocType::uint64;
        case WasmDType::Int64: return ColocType::int64;
        case WasmDType::Float32: return ColocType::float32;
        case WasmDType::Float64: return ColocType::float64;
        default: throw std::invalid_argument("Unsupported dtype for colocalization");
    }
}

double scalar_from_coloc(const ColocScalar& s) {
    switch (s.type) {
        case ColocType::boolean:
        case ColocType::uint8: return static_cast<double>(static_cast<std::uint8_t>(s.bits));
        case ColocType::int8: return static_cast<double>(static_cast<std::int8_t>(s.bits));
        case ColocType::uint16: return static_cast<double>(static_cast<std::uint16_t>(s.bits));
        case ColocType::int16: return static_cast<double>(static_cast<std::int16_t>(s.bits));
        case ColocType::uint32: return static_cast<double>(static_cast<std::uint32_t>(s.bits));
        case ColocType::int32: return static_cast<double>(static_cast<std::int32_t>(s.bits));
        case ColocType::uint64: return static_cast<double>(s.bits);
        case ColocType::int64: {
            std::int64_t v = 0;
            std::memcpy(&v, &s.bits, sizeof(v));
            return static_cast<double>(v);
        }
        case ColocType::float32: {
            std::uint32_t w = static_cast<std::uint32_t>(s.bits);
            float f = 0;
            std::memcpy(&f, &w, sizeof(f));
            return static_cast<double>(f);
        }
        case ColocType::float64: {
            double d = 0;
            std::memcpy(&d, &s.bits, sizeof(d));
            return d;
        }
        default:
            throw std::invalid_argument("Unsupported ColocScalar type");
    }
}

bool pearson_beta_tail_eval(double shape, double x, double& upper_tail, void*) {
    if (!(shape > 0.0) || !std::isfinite(x)) return false;
    upper_tail = slimcv::wasm::math::regularized_beta<slimcv::wasm::math::BetaPolicy::pearson>(shape, shape, 1.0 - x);
    return std::isfinite(upper_tail);
}

GaussianBorder parse_gaussian_border(const std::string& mode) {
    if (mode == "reflect") return GaussianBorder::reflect;
    if (mode == "mirror") return GaussianBorder::mirror;
    if (mode == "nearest" || mode == "edge") return GaussianBorder::nearest;
    if (mode == "constant" || mode == "grid-constant") return GaussianBorder::constant;
    if (mode == "wrap" || mode == "grid-wrap") return GaussianBorder::wrap;
    throw std::invalid_argument("Unsupported border mode: " + mode);
}

std::ptrdiff_t map_border_index(std::ptrdiff_t idx, std::ptrdiff_t len, GaussianBorder border) {
    if (idx >= 0 && idx < len) return idx;
    if (len == 1) {
        return border == GaussianBorder::constant ? -1 : 0;
    }
    switch (border) {
        case GaussianBorder::constant:
            return -1;
        case GaussianBorder::nearest:
            return idx < 0 ? 0 : len - 1;
        case GaussianBorder::wrap: {
            std::ptrdiff_t m = idx % len;
            return m < 0 ? m + len : m;
        }
        case GaussianBorder::reflect: {
            const std::ptrdiff_t period = 2 * len;
            std::ptrdiff_t m = idx % period;
            if (m < 0) m += period;
            return m < len ? m : period - 1 - m;
        }
        case GaussianBorder::mirror: {
            const std::ptrdiff_t period = 2 * (len - 1);
            std::ptrdiff_t m = idx % period;
            if (m < 0) m += period;
            return m < len ? m : period - m;
        }
    }
    return -1;
}

std::vector<double> sobel_nd_blur_axis(const double* src, const std::vector<std::size_t>& shape, std::size_t axis) {
    const std::size_t ndim = shape.size();
    std::vector<std::size_t> kernel_shape(ndim, 3);
    std::vector<std::vector<std::size_t>> coords;
    std::vector<double> weights;

    std::size_t total_taps = 1;
    for (std::size_t d = 0; d < ndim; ++d) total_taps *= 3;

    const double edge[3] = {-1.0, 0.0, 1.0}; // reflected [1, 0, -1]
    const double smooth[3] = {0.25, 0.5, 0.25};

    for (std::size_t idx = 0; idx < total_taps; ++idx) {
        std::vector<std::size_t> c(ndim);
        std::size_t rem = idx;
        double w = 1.0;
        for (std::size_t d = ndim; d-- > 0;) {
            const std::size_t k = rem % 3;
            rem /= 3;
            c[d] = k;
            w *= (d == axis) ? edge[k] : smooth[k];
        }
        if (w != 0.0) {
            coords.push_back(std::move(c));
            weights.push_back(w);
        }
    }

    const std::size_t numel = checked_numel(shape);
    std::vector<double> out(numel, 0.0);
    correlate_sparse_into(src, out.data(), PixelType::float64, shape, kernel_shape,
                          coords, weights.data(), GaussianBorder::reflect, false);
    return out;
}

double sum_interior_abs(const double* arr, const std::vector<std::size_t>& shape) {
    const std::size_t ndim = shape.size();
    for (std::size_t d = 0; d < ndim; ++d) {
        if (shape[d] <= 3) return 0.0;
    }
    double total = 0.0;
    if (ndim == 1) {
        for (std::size_t i = 2; i + 1 < shape[0]; ++i) total += std::abs(arr[i]);
    } else if (ndim == 2) {
        const std::size_t w = shape[1];
        for (std::size_t r = 2; r + 1 < shape[0]; ++r) {
            for (std::size_t c = 2; c + 1 < w; ++c) total += std::abs(arr[r * w + c]);
        }
    } else if (ndim == 3) {
        const std::size_t h = shape[1], w = shape[2];
        for (std::size_t z = 2; z + 1 < shape[0]; ++z) {
            for (std::size_t r = 2; r + 1 < h; ++r) {
                for (std::size_t c = 2; c + 1 < w; ++c) total += std::abs(arr[(z * h + r) * w + c]);
            }
        }
    }
    return total;
}

std::vector<double> to_float64_img_as_float(const WasmInputView& view) {
    const std::size_t n = view.n;
    std::vector<double> out(n);
    switch (view.dtype) {
        case WasmDType::Bool: {
            const auto* p = view.as_typed<std::uint8_t>();
            for (std::size_t i = 0; i < n; ++i) out[i] = p[i] ? 1.0 : 0.0;
            break;
        }
        case WasmDType::UInt8: {
            const auto* p = view.as_typed<std::uint8_t>();
            for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(p[i]) / 255.0;
            break;
        }
        case WasmDType::Int8: {
            const auto* p = view.as_typed<std::int8_t>();
            for (std::size_t i = 0; i < n; ++i) out[i] = std::max(-1.0, static_cast<double>(p[i]) / 127.0);
            break;
        }
        case WasmDType::UInt16: {
            const auto* p = view.as_typed<std::uint16_t>();
            for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(p[i]) / 65535.0;
            break;
        }
        case WasmDType::Int16: {
            const auto* p = view.as_typed<std::int16_t>();
            for (std::size_t i = 0; i < n; ++i) out[i] = std::max(-1.0, static_cast<double>(p[i]) / 32767.0);
            break;
        }
        case WasmDType::UInt32: {
            const auto* p = view.as_typed<std::uint32_t>();
            for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(p[i]) / 4294967295.0;
            break;
        }
        case WasmDType::Int32: {
            const auto* p = view.as_typed<std::int32_t>();
            for (std::size_t i = 0; i < n; ++i) out[i] = std::max(-1.0, static_cast<double>(p[i]) / 2147483647.0);
            break;
        }
        case WasmDType::Float32: {
            const auto* p = view.as_typed<float>();
            for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(p[i]);
            break;
        }
        case WasmDType::Float64: {
            const auto* p = view.as_typed<double>();
            std::memcpy(out.data(), p, n * sizeof(double));
            break;
        }
        default: {
            auto tmp = view_as_const<double>(view);
            out.assign(tmp.begin(), tmp.end());
            break;
        }
    }
    return out;
}

// Compute largest right singular vector of (N x D) centered matrix via Jacobi eigensolver on C = X^T X.
std::vector<double> principal_direction(const double* centered, std::size_t N, std::size_t D) {
    std::vector<double> cov(D * D, 0.0);
    for (std::size_t i = 0; i < N; ++i) {
        const double* row = centered + i * D;
        for (std::size_t a = 0; a < D; ++a) {
            for (std::size_t b = a; b < D; ++b) {
                cov[a * D + b] += row[a] * row[b];
            }
        }
    }
    for (std::size_t a = 0; a < D; ++a) {
        for (std::size_t b = 0; b < a; ++b) cov[a * D + b] = cov[b * D + a];
    }

    std::vector<double> V(D * D, 0.0);
    for (std::size_t i = 0; i < D; ++i) V[i * D + i] = 1.0;

    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0.0;
        for (std::size_t p = 0; p < D; ++p) {
            for (std::size_t q = p + 1; q < D; ++q) {
                off += std::abs(cov[p * D + q]);
            }
        }
        if (off <= 1e-15) break;
        for (std::size_t p = 0; p < D; ++p) {
            for (std::size_t q = p + 1; q < D; ++q) {
                const double apq = cov[p * D + q];
                if (std::abs(apq) <= 1e-30) continue;
                const double app = cov[p * D + p];
                const double aqq = cov[q * D + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                    : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                cov[p * D + p] = app - t * apq;
                cov[q * D + q] = aqq + t * apq;
                cov[p * D + q] = 0.0;
                cov[q * D + p] = 0.0;
                for (std::size_t r = 0; r < D; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = cov[r * D + p];
                    const double arq = cov[r * D + q];
                    cov[r * D + p] = cov[p * D + r] = c * arp - s * arq;
                    cov[r * D + q] = cov[q * D + r] = s * arp + c * arq;
                }
                for (std::size_t r = 0; r < D; ++r) {
                    const double vrp = V[r * D + p];
                    const double vrq = V[r * D + q];
                    V[r * D + p] = c * vrp - s * vrq;
                    V[r * D + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    std::size_t best_col = 0;
    double best_val = cov[0];
    for (std::size_t i = 1; i < D; ++i) {
        if (cov[i * D + i] > best_val) {
            best_val = cov[i * D + i];
            best_col = i;
        }
    }
    std::vector<double> dir(D);
    double norm2 = 0.0;
    for (std::size_t r = 0; r < D; ++r) {
        dir[r] = V[r * D + best_col];
        norm2 += dir[r] * dir[r];
    }
    const double norm = std::sqrt(norm2);
    if (norm > 0.0) {
        for (double& v : dir) v /= norm;
    }
    return dir;
}

// Marching squares fallback for images exceeding find_contours 131072 pixel cap or unsupported value ranges.
Contours marching_squares_fallback(const double* img, const std::uint8_t* mask,
                                   std::size_t rows, std::size_t cols,
                                   double level, bool connect_high) {
    struct Segment { ContourPoint a; ContourPoint b; };
    std::vector<Segment> segments;
    auto valid = [&](std::size_t r, std::size_t c) {
        return !mask || mask[r * cols + c] != 0;
    };
    auto interp = [&](double v0, double v1) {
        if (v1 == v0) return 0.5;
        return (level - v0) / (v1 - v0);
    };
    for (std::size_t r = 0; r + 1 < rows; ++r) {
        for (std::size_t c = 0; c + 1 < cols; ++c) {
            if (!valid(r, c) || !valid(r, c + 1) || !valid(r + 1, c) || !valid(r + 1, c + 1)) continue;
            const double ul = img[r * cols + c];
            const double ur = img[r * cols + c + 1];
            const double ll = img[(r + 1) * cols + c];
            const double lr = img[(r + 1) * cols + c + 1];
            if (std::isnan(ul) || std::isnan(ur) || std::isnan(ll) || std::isnan(lr)) continue;
            unsigned sq = 0;
            if (ul > level) sq |= 1;
            if (ur > level) sq |= 2;
            if (lr > level) sq |= 4;
            if (ll > level) sq |= 8;
            if (sq == 0 || sq == 15) continue;

            const ContourPoint top{static_cast<double>(r), static_cast<double>(c) + interp(ul, ur)};
            const ContourPoint right{static_cast<double>(r) + interp(ur, lr), static_cast<double>(c + 1)};
            const ContourPoint bottom{static_cast<double>(r + 1), static_cast<double>(c) + interp(ll, lr)};
            const ContourPoint left{static_cast<double>(r) + interp(ul, ll), static_cast<double>(c)};

            auto add = [&](ContourPoint p1, ContourPoint p2) { segments.push_back({p1, p2}); };
            switch (sq) {
                case 1: add(top, left); break;
                case 2: add(right, top); break;
                case 3: add(right, left); break;
                case 4: add(bottom, right); break;
                case 5: {
                    const double avg = 0.25 * (ul + ur + ll + lr);
                    if ((avg > level) == connect_high) {
                        add(top, right);
                        add(bottom, left);
                    } else {
                        add(top, left);
                        add(bottom, right);
                    }
                    break;
                }
                case 6: add(bottom, top); break;
                case 7: add(bottom, left); break;
                case 8: add(left, bottom); break;
                case 9: add(top, bottom); break;
                case 10: {
                    const double avg = 0.25 * (ul + ur + ll + lr);
                    if ((avg > level) == connect_high) {
                        add(right, bottom);
                        add(left, top);
                    } else {
                        add(right, top);
                        add(left, bottom);
                    }
                    break;
                }
                case 11: add(right, bottom); break;
                case 12: add(left, right); break;
                case 13: add(top, right); break;
                case 14: add(left, top); break;
            }
        }
    }
    // Assemble connected chains
    auto eq = [](ContourPoint p, ContourPoint q) { return p.row == q.row && p.column == q.column; };
    std::vector<bool> used(segments.size(), false);
    Contours out;
    for (std::size_t i = 0; i < segments.size(); ++i) {
        if (used[i]) continue;
        used[i] = true;
        std::vector<ContourPoint> path{segments[i].a, segments[i].b};
        bool extended = true;
        while (extended) {
            extended = false;
            for (std::size_t j = 0; j < segments.size(); ++j) {
                if (used[j]) continue;
                if (eq(path.back(), segments[j].a)) {
                    path.push_back(segments[j].b);
                    used[j] = true;
                    extended = true;
                } else if (eq(path.front(), segments[j].b)) {
                    path.insert(path.begin(), segments[j].a);
                    used[j] = true;
                    extended = true;
                }
            }
        }
        out.push_back(std::move(path));
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Exposed structs & classes
// ---------------------------------------------------------------------------

struct CircleFitResult {
    bool ok = false;
    double cx = 0.0;
    double cy = 0.0;
    double radius = 0.0;
};

struct EllipseFitResult {
    bool ok = false;
    double cx = 0.0;
    double cy = 0.0;
    double a = 0.0;
    double b = 0.0;
    double theta = 0.0;
};

struct LineFitResult {
    bool ok = false;
    WasmArray origin;
    WasmArray direction;
};

struct LabelResult {
    WasmArray labels;
    double num_labels = 0.0;
};

struct PearsonResultBox {
    double correlation = 0.0;
    double p_value = 0.0;
};

struct MarchingCubesResult {
    WasmArray vertices;
    WasmArray faces;
    WasmArray normals;
    WasmArray values;
};

struct RegionTableResult {
    bool ok = false;
    WasmArray labels;
    WasmArray bboxes;
};

class WasmRegionPropsState {
public:
    WasmRegionPropsState() = default;
    WasmRegionPropsState(const WasmRegionPropsState&) = delete;
    WasmRegionPropsState& operator=(const WasmRegionPropsState&) = delete;

    AlignedByteBuffer labels_storage;
    detail::RegionPropsState state;

    std::size_t region_count() const { return state.regions.size(); }

    WasmArray region_meta() const {
        const std::size_t count = state.regions.size();
        const std::size_t ndim = state.labels.shape.size();
        const std::size_t cols = 1 + 2 * ndim;
        WasmArray out = WasmArray::create<double>({count, cols});
        double* dst = out.mut_ptr<double>();
        for (std::size_t i = 0; i < count; ++i) {
            const auto& reg = state.regions[i];
            double* row = dst + i * cols;
            row[0] = static_cast<double>(reg.label);
            for (std::size_t d = 0; d < ndim; ++d) {
                row[1 + d] = static_cast<double>(reg.start[d]);
                row[1 + ndim + d] = static_cast<double>(reg.stop[d]);
            }
        }
        return out;
    }

    double region_label(std::size_t idx) const {
        if (idx >= state.regions.size()) throw std::out_of_range("region index out of range");
        return static_cast<double>(state.regions[idx].label);
    }

    std::vector<double> region_start(std::size_t idx) const {
        if (idx >= state.regions.size()) throw std::out_of_range("region index out of range");
        const std::size_t ndim = state.labels.shape.size();
        std::vector<double> out(ndim);
        for (std::size_t d = 0; d < ndim; ++d) out[d] = static_cast<double>(state.regions[idx].start[d]);
        return out;
    }

    std::vector<double> region_stop(std::size_t idx) const {
        if (idx >= state.regions.size()) throw std::out_of_range("region index out of range");
        const std::size_t ndim = state.labels.shape.size();
        std::vector<double> out(ndim);
        for (std::size_t d = 0; d < ndim; ++d) out[d] = static_cast<double>(state.regions[idx].stop[d]);
        return out;
    }

    WasmArray region_mask(std::size_t idx) const {
        if (idx >= state.regions.size()) throw std::out_of_range("region index out of range");
        const std::size_t ndim = state.labels.shape.size();
        std::vector<std::size_t> shape(ndim);
        for (std::size_t d = 0; d < ndim; ++d) {
            shape[d] = state.regions[idx].stop[d] - state.regions[idx].start[d];
        }
        WasmArray out(WasmDType::Bool, shape);
        if (out.numel() > 0) {
            detail::regionprops_mask_into(state, idx, out.mut_ptr<std::uint8_t>());
        }
        return out;
    }

    WasmArray region_coords(std::size_t idx) const {
        if (idx >= state.regions.size()) throw std::out_of_range("region index out of range");
        const std::size_t ndim = state.labels.shape.size();
        std::size_t mask_n = 1;
        for (std::size_t d = 0; d < ndim; ++d) {
            mask_n *= (state.regions[idx].stop[d] - state.regions[idx].start[d]);
        }
        std::vector<std::uint8_t> mask(mask_n);
        const std::size_t count = mask_n ? detail::regionprops_mask_into(state, idx, mask.data()) : 0;
        std::vector<std::intptr_t> coords(count * ndim);
        if (count > 0) {
            detail::regionprops_coords_into(state, idx, mask.data(), coords.data());
        }
        WasmArray out = WasmArray::create<std::int32_t>({count, ndim});
        auto* dst = out.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < coords.size(); ++i) {
            dst[i] = static_cast<std::int32_t>(coords[i]);
        }
        return out;
    }

    double region_scaled_count(std::size_t count, double pixel_area) const {
        const auto res = detail::regionprops_scaled_count_f64(count, pixel_area);
        double v = 0.0;
        std::memcpy(&v, &res.bits, sizeof(v));
        return v;
    }

    double region_extent(double area, double area_bbox) const {
        const auto res = detail::regionprops_extent_f64(area, area_bbox);
        double v = 0.0;
        std::memcpy(&v, &res.bits, sizeof(v));
        return v;
    }
};

// ---------------------------------------------------------------------------
// Geometric models & RANSAC
// ---------------------------------------------------------------------------

CircleFitResult fit_circle_wasm(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 2 || view.shape[1] != 2) {
        throw std::invalid_argument("CircleModel.estimate expects (N, 2) data");
    }
    auto pts = view_as_const<double>(view);
    CircleParameters params;
    const bool ok = slimcv::fit_circle(pts.data(), view.shape[0], params);
    return {ok, params.center[0], params.center[1], params.radius};
}

WasmArray circle_residuals_wasm(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                                double cx, double cy, double radius) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 2 || view.shape[1] != 2) {
        throw std::invalid_argument("CircleModel.residuals expects (N, 2) data");
    }
    auto pts = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>({view.shape[0]});
    slimcv::circle_residuals(pts.data(), view.shape[0], {{cx, cy}, radius}, out.mut_ptr<double>());
    return out;
}

WasmArray predict_circle_wasm(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                              double cx, double cy, double radius) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    auto angles = view_as_const<double>(view);
    std::vector<double> cos_v(view.n), sin_v(view.n);
    for (std::size_t i = 0; i < view.n; ++i) {
        cos_v[i] = std::cos(angles[i]);
        sin_v[i] = std::sin(angles[i]);
    }
    auto out_shape = view.shape;
    out_shape.push_back(2);
    WasmArray out = WasmArray::create<double>(out_shape);
    slimcv::predict_circle(cos_v.data(), sin_v.data(), view.n, {{cx, cy}, radius}, out.mut_ptr<double>());
    return out;
}

EllipseFitResult fit_ellipse_wasm(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 2 || view.shape[1] != 2) {
        throw std::invalid_argument("EllipseModel.estimate expects (N, 2) data");
    }
    auto pts = view_as_const<double>(view);
    EllipseParameters params;
    if (slimcv::fit_ellipse(pts.data(), view.shape[0], params)) {
        return {true, params.center[0], params.center[1], params.axis_lengths[0], params.axis_lengths[1], params.theta};
    }
    // Fallback for near-circular ellipses where fit_ellipse's conic term <= 1e-10
    CircleParameters cparams;
    if (view.shape[0] >= 5 && slimcv::fit_circle(pts.data(), view.shape[0], cparams)) {
        return {true, cparams.center[0], cparams.center[1], cparams.radius, cparams.radius, 0.0};
    }
    return {false, 0.0, 0.0, 0.0, 0.0, 0.0};
}

WasmArray ellipse_residuals_wasm(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                                 double cx, double cy, double a, double b, double theta) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 2 || view.shape[1] != 2) {
        throw std::invalid_argument("EllipseModel.residuals expects (N, 2) data");
    }
    auto pts = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>({view.shape[0]});
    if (!slimcv::ellipse_residuals(pts.data(), view.shape[0], {{cx, cy}, {a, b}, theta}, out.mut_ptr<double>())) {
        // Fallback: circle distance if a == b or degenerate LM
        const double ct = std::cos(theta), st = std::sin(theta);
        double* dst = out.mut_ptr<double>();
        for (std::size_t i = 0; i < view.shape[0]; ++i) {
            const double dx = pts[2 * i] - cx;
            const double dy = pts[2 * i + 1] - cy;
            const double xr = dx * ct + dy * st;
            const double yr = -dx * st + dy * ct;
            const double t = std::atan2(yr * a, xr * b);
            const double ex = a * std::cos(t);
            const double ey = b * std::sin(t);
            dst[i] = std::hypot(xr - ex, yr - ey);
        }
    }
    return out;
}

WasmArray predict_ellipse_wasm(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                               double cx, double cy, double a, double b, double theta) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    auto angles = view_as_const<double>(view);
    std::vector<double> cos_v(view.n), sin_v(view.n);
    for (std::size_t i = 0; i < view.n; ++i) {
        cos_v[i] = std::cos(angles[i]);
        sin_v[i] = std::sin(angles[i]);
    }
    auto out_shape = view.shape;
    out_shape.push_back(2);
    WasmArray out = WasmArray::create<double>(out_shape);
    slimcv::predict_ellipse(cos_v.data(), sin_v.data(), view.n, {{cx, cy}, {a, b}, theta}, out.mut_ptr<double>());
    return out;
}

LineFitResult line_model_nd_fit_wasm(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 2 || view.shape[1] < 2) {
        throw std::invalid_argument("Input data must be at least 2D with >= 2 columns");
    }
    const std::size_t N = view.shape[0];
    const std::size_t D = view.shape[1];
    if (N < 2) {
        return {false, WasmArray::create<double>({0}), WasmArray::create<double>({0})};
    }
    auto pts = view_as_const<double>(view);
    WasmArray origin = WasmArray::create<double>({D});
    WasmArray direction = WasmArray::create<double>({D});

    if (N == 2 && (D == 2 || D == 3)) {
        if (slimcv::line_model_nd_two_point(pts.data(), D, origin.mut_ptr<double>(), direction.mut_ptr<double>())) {
            return {true, std::move(origin), std::move(direction)};
        }
    }

    double* orig = origin.mut_ptr<double>();
    double* dir = direction.mut_ptr<double>();
    std::fill(orig, orig + D, 0.0);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t d = 0; d < D; ++d) orig[d] += pts[i * D + d];
    }
    for (std::size_t d = 0; d < D; ++d) orig[d] /= static_cast<double>(N);

    if (N == 2) {
        double norm2 = 0.0;
        for (std::size_t d = 0; d < D; ++d) {
            dir[d] = (pts[D + d] - orig[d]) - (pts[d] - orig[d]);
            norm2 += dir[d] * dir[d];
        }
        const double norm = std::sqrt(norm2);
        if (norm > 0.0) {
            for (std::size_t d = 0; d < D; ++d) dir[d] /= norm;
        }
        return {true, std::move(origin), std::move(direction)};
    }

    std::vector<double> centered(N * D);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t d = 0; d < D; ++d) centered[i * D + d] = pts[i * D + d] - orig[d];
    }
    const auto pdir = principal_direction(centered.data(), N, D);
    std::memcpy(dir, pdir.data(), D * sizeof(double));
    return {true, std::move(origin), std::move(direction)};
}

WasmArray line_model_nd_residuals_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    std::uintptr_t optr, int odt, const std::vector<double>& oshape_js,
    std::uintptr_t dptr, int ddt, const std::vector<double>& dshape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    auto oview = WasmInputView::from_wasm_heap(optr, odt, oshape_js);
    auto dview = WasmInputView::from_wasm_heap(dptr, ddt, dshape_js);
    if (view.shape.size() != 2 || view.shape[1] < 2) {
        throw std::invalid_argument("Input data must be at least 2D");
    }
    const std::size_t N = view.shape[0];
    const std::size_t D = view.shape[1];
    if (oview.n != D || dview.n != D) {
        throw std::invalid_argument("origin/direction dimension mismatch");
    }
    const auto pts = view_as_const<double>(view);
    const auto orig = view_as_const<double>(oview);
    const auto dir = view_as_const<double>(dview);
    WasmArray out = WasmArray::create<double>({N});
    double* dst = out.mut_ptr<double>();
    for (std::size_t i = 0; i < N; ++i) {
        double proj = 0.0;
        for (std::size_t d = 0; d < D; ++d) proj += (pts[i * D + d] - orig[d]) * dir[d];
        double sq = 0.0;
        for (std::size_t d = 0; d < D; ++d) {
            const double diff = (pts[i * D + d] - orig[d]) - proj * dir[d];
            sq += diff * diff;
        }
        dst[i] = std::sqrt(sq);
    }
    return out;
}

WasmArray line_model_nd_predict_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    std::uintptr_t optr, int odt, const std::vector<double>& oshape_js,
    std::uintptr_t dptr, int ddt, const std::vector<double>& dshape_js,
    int axis_in) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    auto oview = WasmInputView::from_wasm_heap(optr, odt, oshape_js);
    auto dview = WasmInputView::from_wasm_heap(dptr, ddt, dshape_js);
    const std::size_t D = oview.n;
    if (D < 2 || dview.n != D) {
        throw std::invalid_argument("Direction vector should be same length as origin point");
    }
    int axis = axis_in;
    if (axis < 0) axis += static_cast<int>(D);
    if (axis < 0 || axis >= static_cast<int>(D)) {
        throw std::invalid_argument("axis out of bounds");
    }
    const auto x = view_as_const<double>(view);
    const auto orig = view_as_const<double>(oview);
    const auto dir = view_as_const<double>(dview);
    if (dir[static_cast<std::size_t>(axis)] == 0.0) {
        throw std::invalid_argument("Line parallel to axis");
    }

    auto out_shape = view.shape;
    out_shape.push_back(D);
    WasmArray out = WasmArray::create<double>(out_shape);
    double* dst = out.mut_ptr<double>();
    const std::size_t count = view.n;
    const std::size_t ax = static_cast<std::size_t>(axis);

    if (view.shape.size() == 1 && count >= 128 && count <= 65536) {
        if (D == 2 && slimcv::line_model_nd_predict_2d(x.data(), count, orig.data(), dir.data(), ax, dst)) {
            return out;
        }
        if (D == 3 && slimcv::line_model_nd_predict_3d(x.data(), count, orig.data(), dir.data(), ax, dst)) {
            return out;
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        const double len = (x[i] - orig[ax]) / dir[ax];
        for (std::size_t d = 0; d < D; ++d) {
            dst[i * D + d] = orig[d] + len * dir[d];
        }
    }
    return out;
}

double ransac_trial_limit_wasm(std::size_t inliers, std::size_t samples, std::size_t minimum, double probability) {
    return slimcv::ransac_trial_limit(inliers, samples, minimum, probability);
}

// ---------------------------------------------------------------------------
// Polygon operations
// ---------------------------------------------------------------------------

WasmArray approximate_polygon_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js, double tolerance) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2 || view.shape[1] != 2) {
        throw std::invalid_argument("approximate_polygon expects (N, 2) coords");
    }
    const std::size_t count = view.shape[0];
    auto pts = view_as_const<double>(view);
    if (tolerance <= 0.0 || count <= 2) {
        WasmArray out = WasmArray::create<double>({count, 2});
        if (!pts.empty()) {
            std::memcpy(out.mut_ptr<double>(), pts.data(), pts.size() * sizeof(double));
        }
        return out;
    }

    std::vector<std::uint8_t> keep(count, 0);
    std::vector<double> distances(count, 0.0);
    const detail::ApproximatePolygonInput input{pts.data(), count, 2, 1};
    bool ok = detail::approximate_polygon_select(input, tolerance, keep.data(), distances.data(),
                                                 slimcv::get_num_threads(), nullptr, nullptr);
    if (!ok) {
        // General fallback for nonfinite/edge rounding states
        std::fill(keep.begin(), keep.end(), 0);
        keep[0] = 1;
        keep[count - 1] = 1;
        std::vector<std::pair<std::size_t, std::size_t>> stack;
        stack.emplace_back(0, count - 1);
        while (!stack.empty()) {
            const auto [start, end] = stack.back();
            stack.pop_back();
            if (end <= start + 1) continue;
            const double r0 = pts[2 * start], c0 = pts[2 * start + 1];
            const double r1 = pts[2 * end], c1 = pts[2 * end + 1];
            const double dr = r1 - r0, dc = c1 - c0;
            const double angle = -std::atan2(dr, dc);
            const double seg_dist = c0 * std::sin(angle) + r0 * std::cos(angle);
            const double sa = std::sin(angle), ca = std::cos(angle);
            double max_d = -1.0;
            std::size_t max_idx = start;
            bool any_gt = false;
            for (std::size_t i = start + 1; i < end; ++i) {
                const double dr0 = pts[2 * i] - r0, dc0 = pts[2 * i + 1] - c0;
                const double dr1 = pts[2 * i] - r1, dc1 = pts[2 * i + 1] - c1;
                const double p0 = dr0 * dr + dc0 * dc;
                const double p1 = -dr1 * dr - dc1 * dc;
                double d = 0.0;
                if (p0 > 0.0 && p1 > 0.0) {
                    d = std::abs(pts[2 * i] * ca + pts[2 * i + 1] * sa - seg_dist);
                } else {
                    d = std::min(std::hypot(dc0, dr0), std::hypot(dc1, dr1));
                }
                if (d > max_d) {
                    max_d = d;
                    max_idx = i;
                }
                if (d > tolerance) any_gt = true;
            }
            if (any_gt) {
                stack.emplace_back(max_idx, end);
                stack.emplace_back(start, max_idx);
                keep[max_idx] = 1;
            }
        }
    }

    std::size_t kept = 0;
    for (std::uint8_t k : keep) kept += (k != 0);
    WasmArray out = WasmArray::create<double>({kept, 2});
    double* dst = out.mut_ptr<double>();
    std::size_t pos = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (keep[i]) {
            dst[2 * pos] = pts[2 * i];
            dst[2 * pos + 1] = pts[2 * i + 1];
            ++pos;
        }
    }
    return out;
}

WasmArray subdivide_polygon_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
                                 int degree, bool preserve_ends) {
    if (degree < 1 || degree > 7) {
        throw std::invalid_argument("Invalid B-Spline degree. Only degree 1 - 7 is supported.");
    }
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2 || view.shape[1] != 2 || view.shape[0] < 1) {
        throw std::invalid_argument("subdivide_polygon expects non-empty (N, 2) coords");
    }
    auto pts = view_as_const<double>(view);
    std::size_t count = view.shape[0];
    const bool circular = (pts[0] == pts[2 * (count - 1)] && pts[1] == pts[2 * (count - 1) + 1]);
    if (circular) {
        --count;
    }
    const std::size_t L = static_cast<std::size_t>((degree + 3) / 2);
    if (!circular && count < L) {
        // If too short for valid convolution, output has 0 (or 2 if preserve_ends) rows
        const std::size_t rows = preserve_ends ? 2 : 0;
        WasmArray out = WasmArray::create<double>({rows, 2});
        if (preserve_ends && count >= 1) {
            double* dst = out.mut_ptr<double>();
            dst[0] = pts[0];
            dst[1] = pts[1];
            dst[2] = pts[2 * (count - 1)];
            dst[3] = pts[2 * (count - 1) + 1];
        }
        return out;
    }
    const std::size_t M = circular ? count : (count - L + 1);
    const std::size_t extra = circular ? 1 : (preserve_ends ? 2 : 0);
    const std::size_t out_rows = 2 * M + extra;
    WasmArray out = WasmArray::create<double>({out_rows, 2});
    const detail::SubdividePolygonInput input{pts.data(), count, 2, 1};
    const bool ok = detail::subdivide_polygon_into(input, static_cast<unsigned>(degree), circular,
                                                   preserve_ends, out.mut_ptr<double>(),
                                                   slimcv::get_num_threads());
    if (!ok) {
        throw std::runtime_error("subdivide_polygon failed on non-finite or invalid coordinates");
    }
    return out;
}

WasmArray points_in_poly_wasm(std::uintptr_t pptr, int pdt, const std::vector<double>& pshape_js,
                              std::uintptr_t vptr, int vdt, const std::vector<double>& vshape_js) {
    auto pview = WasmInputView::from_wasm_heap(pptr, pdt, pshape_js);
    auto vview = WasmInputView::from_wasm_heap(vptr, vdt, vshape_js);
    if (pview.shape.size() != 2 || pview.shape[1] != 2 ||
        vview.shape.size() != 2 || vview.shape[1] != 2) {
        throw std::invalid_argument("points_in_poly expects (N, 2) points and (M, 2) verts");
    }
    const std::size_t n_pts = pview.shape[0];
    const std::size_t n_verts = vview.shape[0];
    if (n_verts == 0 && n_pts != 0) {
        throw std::invalid_argument("polygon vertices must be nonempty for nonempty work");
    }
    const auto p_f64 = view_as_const<double>(pview);
    const auto v_f64 = view_as_const<double>(vview);
    std::vector<double> x(n_pts), y(n_pts), vx(n_verts), vy(n_verts);
    for (std::size_t i = 0; i < n_pts; ++i) {
        x[i] = p_f64[2 * i];
        y[i] = p_f64[2 * i + 1];
    }
    for (std::size_t i = 0; i < n_verts; ++i) {
        vx[i] = v_f64[2 * i];
        vy[i] = v_f64[2 * i + 1];
    }
    WasmArray out(WasmDType::Bool, {n_pts});
    const detail::PolygonView poly{vx.data(), vy.data(), n_verts};
    detail::points_in_poly(poly, x.data(), y.data(), n_pts, out.mut_ptr<std::uint8_t>(),
                           slimcv::get_num_threads());
    return out;
}

WasmArray grid_points_in_poly_wasm(std::size_t rows, std::size_t cols,
                                   std::uintptr_t vptr, int vdt, const std::vector<double>& vshape_js,
                                   bool binarize) {
    auto vview = WasmInputView::from_wasm_heap(vptr, vdt, vshape_js);
    if (vview.shape.size() != 2 || vview.shape[1] != 2) {
        throw std::invalid_argument("grid_points_in_poly expects (M, 2) verts");
    }
    const std::size_t n_verts = vview.shape[0];
    if (n_verts == 0 && rows * cols != 0) {
        throw std::invalid_argument("polygon vertices must be nonempty for nonempty work");
    }
    const auto v_f64 = view_as_const<double>(vview);
    std::vector<double> vx(n_verts), vy(n_verts);
    for (std::size_t i = 0; i < n_verts; ++i) {
        vx[i] = v_f64[2 * i];
        vy[i] = v_f64[2 * i + 1];
    }
    WasmArray out(binarize ? WasmDType::Bool : WasmDType::UInt8, {rows, cols});
    const detail::PolygonView poly{vx.data(), vy.data(), n_verts};
    std::uint8_t* dst = out.mut_ptr<std::uint8_t>();
    detail::grid_points_in_poly(poly, rows, cols, dst, slimcv::get_num_threads());
    if (binarize) {
        for (std::size_t i = 0; i < rows * cols; ++i) dst[i] = dst[i] ? 1 : 0;
    }
    return out;
}

// ---------------------------------------------------------------------------
// block_reduce (default sum path in C++)
// ---------------------------------------------------------------------------

WasmArray block_reduce_sum_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
                                const std::vector<double>& block_sizes_js, double cval) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    const std::size_t rank = view.shape.size();
    if (block_sizes_js.size() != rank) {
        throw std::invalid_argument("block_size length must match image ndim");
    }
    std::vector<std::size_t> factors(rank);
    std::vector<std::size_t> padded_shape(rank);
    std::vector<std::size_t> out_shape(rank);
    bool needs_pad = false;
    for (std::size_t d = 0; d < rank; ++d) {
        if (block_sizes_js[d] < 1) {
            throw std::invalid_argument("Down-sampling factors must be >= 1");
        }
        factors[d] = static_cast<std::size_t>(block_sizes_js[d]);
        const std::size_t rem = view.shape[d] % factors[d];
        const std::size_t pad = rem ? (factors[d] - rem) : 0;
        if (pad) needs_pad = true;
        padded_shape[d] = view.shape[d] + pad;
        out_shape[d] = padded_shape[d] / factors[d];
    }

    // Pad with cval into contiguous native buffer matching input dtype
    const std::size_t item = dtype_size(view.dtype);
    const std::size_t pad_n = checked_numel(padded_shape);
    std::vector<std::uint8_t> padded_bytes;
    const void* src_ptr = view.ptr;

    auto fill_cval = [&](std::uint8_t* dst, std::size_t count) {
        switch (view.dtype) {
            case WasmDType::Bool: {
                const std::uint8_t v = (cval != 0.0) ? 1 : 0;
                std::fill_n(dst, count, v);
                break;
            }
            case WasmDType::UInt8: {
                const auto v = static_cast<std::uint8_t>(cval);
                std::fill_n(dst, count, v);
                break;
            }
            case WasmDType::Int8: {
                const auto v = static_cast<std::int8_t>(cval);
                std::fill_n(reinterpret_cast<std::int8_t*>(dst), count, v);
                break;
            }
            case WasmDType::UInt16: {
                const auto v = static_cast<std::uint16_t>(cval);
                std::fill_n(reinterpret_cast<std::uint16_t*>(dst), count, v);
                break;
            }
            case WasmDType::Int16: {
                const auto v = static_cast<std::int16_t>(cval);
                std::fill_n(reinterpret_cast<std::int16_t*>(dst), count, v);
                break;
            }
            case WasmDType::UInt32: {
                const auto v = static_cast<std::uint32_t>(cval);
                std::fill_n(reinterpret_cast<std::uint32_t*>(dst), count, v);
                break;
            }
            case WasmDType::Int32: {
                const auto v = static_cast<std::int32_t>(cval);
                std::fill_n(reinterpret_cast<std::int32_t*>(dst), count, v);
                break;
            }
            case WasmDType::UInt64: {
                const auto v = static_cast<std::uint64_t>(cval);
                std::fill_n(reinterpret_cast<std::uint64_t*>(dst), count, v);
                break;
            }
            case WasmDType::Int64: {
                const auto v = static_cast<std::int64_t>(cval);
                std::fill_n(reinterpret_cast<std::int64_t*>(dst), count, v);
                break;
            }
            case WasmDType::Float32: {
                const auto v = static_cast<float>(cval);
                std::fill_n(reinterpret_cast<float*>(dst), count, v);
                break;
            }
            case WasmDType::Float64: {
                std::fill_n(reinterpret_cast<double*>(dst), count, cval);
                break;
            }
            default:
                throw std::invalid_argument("Unsupported dtype for block_reduce");
        }
    };

    if (needs_pad) {
        padded_bytes.resize(pad_n * item);
        fill_cval(padded_bytes.data(), pad_n);
        if (view.n > 0) {
            const auto* src = static_cast<const std::uint8_t*>(view.ptr);
            std::vector<std::size_t> src_strides(rank, 1), dst_strides(rank, 1);
            for (std::size_t d = rank; d-- > 0;) {
                if (d + 1 < rank) {
                    src_strides[d] = src_strides[d + 1] * view.shape[d + 1];
                    dst_strides[d] = dst_strides[d + 1] * padded_shape[d + 1];
                }
            }
            for (std::size_t idx = 0; idx < view.n; ++idx) {
                std::size_t rem = idx;
                std::size_t dst_idx = 0;
                for (std::size_t d = 0; d < rank; ++d) {
                    const std::size_t coord = rem / src_strides[d];
                    rem %= src_strides[d];
                    dst_idx += coord * dst_strides[d];
                }
                std::memcpy(padded_bytes.data() + dst_idx * item, src + idx * item, item);
            }
        }
        src_ptr = padded_bytes.data();
    }

    WasmDType out_dt = WasmDType::Float64;
    if (view.dtype == WasmDType::Float32) out_dt = WasmDType::Float32;
    else if (view.dtype == WasmDType::Float64) out_dt = WasmDType::Float64;
    else if (view.dtype == WasmDType::UInt8 || view.dtype == WasmDType::UInt16 ||
             view.dtype == WasmDType::UInt32 || view.dtype == WasmDType::UInt64) {
        out_dt = WasmDType::UInt64;
    } else {
        out_dt = WasmDType::Int64;
    }

    WasmArray out(out_dt, out_shape);
    const auto out_strides = c_byte_strides(out_shape, dtype_size(out_dt));
    const detail::BlockReduceInput br_in{src_ptr, to_pixel_type(view.dtype), false, padded_shape};
    detail::block_reduce_sum(br_in, factors, out.bytes.data(), out_strides);
    return out;
}

// ---------------------------------------------------------------------------
// blur_effect & rgb2gray helper
// ---------------------------------------------------------------------------

WasmArray rgb2gray_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 3 || (view.shape[2] != 3 && view.shape[2] != 4)) {
        throw std::invalid_argument("rgb2gray expects (H, W, 3) input");
    }
    const std::size_t h = view.shape[0], w = view.shape[1];
    if (view.shape[2] == 3) {
        if (view.dtype == WasmDType::UInt8) {
            WasmArray out = WasmArray::create<double>({h, w});
            slimcv::rgb2gray_into(view.as_typed<std::uint8_t>(), out.mut_ptr<double>(), h, w);
            return out;
        }
        if (view.dtype == WasmDType::Float32) {
            WasmArray out = WasmArray::create<float>({h, w});
            slimcv::rgb2gray_into(view.as_typed<float>(), out.mut_ptr<float>(), h, w);
            return out;
        }
    }
    auto f64 = to_float64_img_as_float(view);
    WasmArray out = WasmArray::create<double>({h, w});
    if (view.shape[2] == 3) {
        slimcv::rgb2gray_into(f64.data(), out.mut_ptr<double>(), h, w);
    } else {
        double* dst = out.mut_ptr<double>();
        for (std::size_t i = 0; i < h * w; ++i) {
            dst[i] = 0.2125 * f64[4 * i] + 0.7154 * f64[4 * i + 1] + 0.0721 * f64[4 * i + 2];
        }
    }
    return out;
}

std::vector<double> blur_effect_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js, int h_size) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (h_size <= 0) throw std::invalid_argument("h_size must be positive");
    const std::size_t ndim = view.shape.size();
    for (std::size_t d = 0; d < ndim; ++d) {
        if (view.shape[d] == 0) {
            throw std::invalid_argument("blur_effect requires positive spatial axes");
        }
    }
    if (ndim < 1 || ndim > 3) {
        throw std::invalid_argument("blur_effect expects 1D, 2D, or 3D image");
    }

    ConstTypedView<double> f64_view;
    std::vector<double> img_owned;
    const double* img_ptr = nullptr;
    if (view.dtype == WasmDType::Float64) {
        f64_view = view_as_const<double>(view);
        img_ptr = f64_view.data();
    } else {
        img_owned = to_float64_img_as_float(view);
        img_ptr = img_owned.data();
    }
    const std::size_t numel = view.n;
    const double eps = std::numeric_limits<double>::epsilon();
    const int workers = slimcv::get_num_threads();
    std::vector<double> B;
    B.reserve(ndim);

    for (std::size_t ax = 0; ax < ndim; ++ax) {
        std::vector<double> filt(numel);
        const bool ok = detail::uniform_filter1d_into(
            img_ptr, filt.data(), PixelType::float64, view.shape, ax,
            static_cast<std::size_t>(h_size), workers);
        if (!ok) {
            // Reflect uniform filter1d fallback (for nonfinite/extreme inputs)
            std::vector<std::size_t> strides(ndim, 1);
            for (std::size_t d = ndim; d-- > 0;) {
                if (d + 1 < ndim) strides[d] = strides[d + 1] * view.shape[d + 1];
            }
            const std::ptrdiff_t len = static_cast<std::ptrdiff_t>(view.shape[ax]);
            const std::ptrdiff_t left = h_size / 2;
            const std::size_t outer = numel / (view.shape[ax] * strides[ax]);
            const std::size_t inner = strides[ax];
            for (std::size_t o = 0; o < outer; ++o) {
                for (std::size_t in = 0; in < inner; ++in) {
                    const std::size_t base = o * view.shape[ax] * inner + in;
                    for (std::ptrdiff_t i = 0; i < len; ++i) {
                        double acc = 0.0;
                        for (std::ptrdiff_t k = 0; k < h_size; ++k) {
                            const std::ptrdiff_t si = map_border_index(i + k - left, len, GaussianBorder::reflect);
                            acc += img_ptr[base + static_cast<std::size_t>(si) * inner];
                        }
                        filt[base + static_cast<std::size_t>(i) * inner] = acc / static_cast<double>(h_size);
                    }
                }
            }
        }

        auto sobel_sharp = sobel_nd_blur_axis(img_ptr, view.shape, ax);
        auto sobel_blur = sobel_nd_blur_axis(filt.data(), view.shape, ax);
        std::vector<double> T(numel);
        for (std::size_t i = 0; i < numel; ++i) {
            const double s_val = std::max(eps, std::abs(sobel_sharp[i]));
            const double b_val = std::max(eps, std::abs(sobel_blur[i]));
            sobel_sharp[i] = s_val;
            T[i] = std::max(0.0, s_val - b_val);
        }
        const double M1 = sum_interior_abs(sobel_sharp.data(), view.shape);
        const double M2 = sum_interior_abs(T.data(), view.shape);
        B.push_back(std::abs(M1 - M2) / M1);
    }
    return B;
}

// ---------------------------------------------------------------------------
// Moments, centroid, inertia_tensor, inertia_tensor_eigvals
// ---------------------------------------------------------------------------

WasmArray moments_project_wasm(
    std::uintptr_t cptr, int cdt, const std::vector<double>& cshape_js,
    std::uintptr_t pptr, int pdt, const std::vector<double>& pshape_js,
    std::size_t axis) {
    auto cview = WasmInputView::from_wasm_heap(cptr, cdt, cshape_js);
    auto pview = WasmInputView::from_wasm_heap(pptr, pdt, pshape_js);
    const std::size_t rank = cview.shape.size();
    if (axis >= rank || pview.shape.size() != 2 || pview.shape[0] != cview.shape[axis]) {
        throw std::invalid_argument("moments_project shape/axis mismatch");
    }
    const std::size_t K = pview.shape[1];
    std::vector<std::size_t> out_shape = cview.shape;
    out_shape[axis] = K;
    const int workers = slimcv::get_num_threads();

    if (cview.dtype == WasmDType::Float32 && pview.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(out_shape);
        detail::moments_project(cview.as_typed<float>(), cview.shape, pview.as_typed<float>(),
                                K, axis, out.mut_ptr<float>(), workers);
        return out;
    }
    if (cview.dtype == WasmDType::Complex64 && pview.dtype == WasmDType::Complex64) {
        WasmArray out = WasmArray::create<std::complex<float>>(out_shape);
        detail::moments_project(cview.as_typed<std::complex<float>>(), cview.shape,
                                pview.as_typed<std::complex<float>>(), K, axis,
                                out.mut_ptr<std::complex<float>>(), workers);
        return out;
    }
    if (cview.dtype == WasmDType::Complex128 && pview.dtype == WasmDType::Complex128) {
        WasmArray out = WasmArray::create<std::complex<double>>(out_shape);
        detail::moments_project(cview.as_typed<std::complex<double>>(), cview.shape,
                                pview.as_typed<std::complex<double>>(), K, axis,
                                out.mut_ptr<std::complex<double>>(), workers);
        return out;
    }

    const auto c64 = view_as_const<double>(cview);
    const auto p64 = view_as_const<double>(pview);
    WasmArray out = WasmArray::create<double>(out_shape);
    detail::moments_project(c64.data(), cview.shape, p64.data(), K, axis,
                            out.mut_ptr<double>(), workers);
    return out;
}

WasmArray moments_coords_reduce_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 3) {
        throw std::invalid_argument("moments_coords_reduce expects (N, D, K) powers");
    }
    const std::size_t N = view.shape[0];
    const std::size_t D = view.shape[1];
    const std::size_t K = view.shape[2];
    const int workers = slimcv::get_num_threads();
    std::vector<std::size_t> out_shape(D, K);

    if (D >= 1 && D <= 3 && K > 1 && N >= 1) {
        if (view.dtype == WasmDType::Float32) {
            WasmArray out = WasmArray::create<float>(out_shape);
            const unsigned flags = detail::moments_coords_reduce(
                view.as_typed<float>(), N, D, K, out.mut_ptr<float>(), workers);
            if (flags == 0) return out;
        } else if (view.dtype == WasmDType::Float64) {
            WasmArray out = WasmArray::create<double>(out_shape);
            const unsigned flags = detail::moments_coords_reduce(
                view.as_typed<double>(), N, D, K, out.mut_ptr<double>(), workers);
            if (flags == 0) return out;
        }
    }

    // General D or K==1 fallback
    const auto f64 = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>(out_shape);
    double* dst = out.mut_ptr<double>();
    const std::size_t out_n = out.numel();
    std::vector<std::size_t> exps(D);
    for (std::size_t cell = 0; cell < out_n; ++cell) {
        std::size_t rem = cell;
        for (std::size_t d = D; d-- > 0;) {
            exps[d] = rem % K;
            rem /= K;
        }
        double sum = 0.0;
        for (std::size_t p = 0; p < N; ++p) {
            double prod = 1.0;
            for (std::size_t d = 0; d < D; ++d) {
                prod *= f64[(p * D + d) * K + exps[d]];
            }
            sum += prod;
        }
        dst[cell] = sum;
    }
    return out;
}

WasmArray inertia_tensor_wasm(
    std::uintptr_t dptr, int ddt, const std::vector<double>& dshape_js,
    std::uintptr_t mptr, int mdt, const std::vector<double>& mshape_js,
    double total, double mu0) {
    auto dview = WasmInputView::from_wasm_heap(dptr, ddt, dshape_js);
    auto mview = WasmInputView::from_wasm_heap(mptr, mdt, mshape_js);
    if (dview.shape.size() != 1 || mview.shape.size() != 1) {
        throw std::invalid_argument("inertia_tensor requires 1D diagonal and mixed arrays");
    }
    const std::size_t n = dview.shape[0];
    if (mview.shape[0] != n * (n - 1) / 2) {
        throw std::invalid_argument("inertia_tensor mixed length mismatch");
    }
    if (dview.dtype == WasmDType::Float32 && mview.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>({n, n});
        detail::inertia_tensor(dview.as_typed<float>(), mview.as_typed<float>(),
                               n, static_cast<float>(total), static_cast<float>(mu0),
                               out.mut_ptr<float>());
        return out;
    }
    const auto d64 = view_as_const<double>(dview);
    const auto m64 = view_as_const<double>(mview);
    WasmArray out = WasmArray::create<double>({n, n});
    detail::inertia_tensor(d64.data(), m64.data(), n, total, mu0, out.mut_ptr<double>());
    return out;
}

std::vector<double> inertia_eigvals_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2 || view.shape[0] != view.shape[1] || view.shape[0] < 1) {
        throw std::invalid_argument("inertia_tensor_eigvals expects square matrix");
    }
    const std::size_t n = view.shape[0];
    if (n <= 64) {
        const auto f64 = view_as_const<double>(view);
        std::vector<const void*> fields(n * (n + 1) / 2);
        std::size_t k = 0;
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = r; c < n; ++c) {
                fields[k++] = f64.data() + c * n + r; // lower triangle accessed column-wise
            }
        }
        std::vector<double> eig(n);
        if (slimcv::symmetric_eigenvalues_into(fields.data(), eig.data(), 1, n, false, false)) {
            for (double& v : eig) v = std::max(0.0, v);
            std::sort(eig.begin(), eig.end(), std::greater<double>());
            return eig;
        }
    }
    // Jacobi symmetric eigensolver fallback for general N or non-fast matrices
    const auto A_view = view_as_const<double>(view);
    std::vector<double> A(A_view.begin(), A_view.end());
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = r + 1; c < n; ++c) A[r * n + c] = A[c * n + r];
    }
    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0.0;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) off += std::abs(A[p * n + q]);
        }
        if (off <= 1e-15) break;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = A[p * n + q];
                if (std::abs(apq) <= 1e-30) continue;
                const double app = A[p * n + p], aqq = A[q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                    : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (std::size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
            }
        }
    }
    std::vector<double> eig(n);
    for (std::size_t i = 0; i < n; ++i) eig[i] = std::max(0.0, A[i * n + i]);
    std::sort(eig.begin(), eig.end(), std::greater<double>());
    return eig;
}

WasmArray moments_normalize_default_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2 || view.shape[0] != 4 || view.shape[1] != 4) {
        throw std::invalid_argument("moments_normalize_default expects 4x4 array");
    }
    if (view.dtype == WasmDType::Float32) {
        const float* in = view.as_typed<float>();
        const double mass = static_cast<double>(in[0]);
        bool ok = std::isfinite(mass) && mass >= 1e-6 && mass <= 1e6;
        for (std::size_t i = 0; ok && i < 16; ++i) {
            const double val = static_cast<double>(in[i]);
            const double mag = std::abs(val);
            if (!std::isfinite(val) || (val != 0.0 && (mag < 1e-12 || mag > 1e12))) ok = false;
        }
        if (ok) {
            WasmArray out = WasmArray::create<float>({4, 4});
            detail::moments_normalize_default(in, true, out.mut_ptr<float>());
            return out;
        }
    }
    const auto f64 = view_as_const<double>(view);
    const double mass = f64[0];
    bool ok = std::isfinite(mass) && mass >= 1e-6 && mass <= 1e6;
    for (std::size_t i = 0; ok && i < 16; ++i) {
        const double mag = std::abs(f64[i]);
        if (!std::isfinite(f64[i]) || (f64[i] != 0.0 && (mag < 1e-12 || mag > 1e12))) ok = false;
    }
    WasmArray out = WasmArray::create<double>({4, 4});
    if (ok) {
        detail::moments_normalize_default(f64.data(), false, out.mut_ptr<double>());
        return out;
    }
    double* dst = out.mut_ptr<double>();
    for (std::size_t p = 0; p < 4; ++p) {
        for (std::size_t q = 0; q < 4; ++q) {
            if (p + q < 2) {
                dst[p * 4 + q] = std::numeric_limits<double>::quiet_NaN();
            } else {
                const double denom = std::pow(mass, static_cast<double>(p + q) / 2.0 + 1.0);
                dst[p * 4 + q] = f64[p * 4 + q] / denom;
            }
        }
    }
    return out;
}

WasmArray moments_hu_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2 || view.shape[0] < 4 || view.shape[1] < 4) {
        throw std::invalid_argument("moments_hu requires 2D array with shape >= (4, 4)");
    }
    const std::ptrdiff_t rs = static_cast<std::ptrdiff_t>(view.shape[1]);
    if (view.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>({7});
        detail::moments_hu(view.as_typed<float>(), rs, 1, out.mut_ptr<float>());
        return out;
    }
    const auto f64 = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>({7});
    detail::moments_hu(f64.data(), rs, 1, out.mut_ptr<double>());
    return out;
}

// ---------------------------------------------------------------------------
// Euler number, perimeter, perimeter_crofton, shannon_entropy
// ---------------------------------------------------------------------------

double euler_number_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js, int connectivity) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    const std::size_t ndim = view.shape.size();
    if (ndim != 2 && ndim != 3) {
        throw std::invalid_argument("euler_number supports 2D and 3D images only");
    }
    if (connectivity <= 0) connectivity = static_cast<int>(ndim);
    if (ndim == 3 && connectivity == 2) {
        throw std::invalid_argument("For 3D images, Euler number is implemented for connectivities 1 and 3 only");
    }

    const std::size_t d0 = ndim == 3 ? view.shape[0] : 1;
    const std::size_t h0 = ndim == 3 ? view.shape[1] : view.shape[0];
    const std::size_t w0 = ndim == 3 ? view.shape[2] : view.shape[1];
    const std::size_t dp = ndim == 3 ? d0 + 2 : 1;
    const std::size_t hp = h0 + 2;
    const std::size_t wp = w0 + 2;
    std::vector<std::uint8_t> padded(dp * hp * wp, 0);

    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        const auto* src = view.as_typed<std::uint8_t>();
        if (ndim == 2) {
            for (std::size_t r = 0; r < h0; ++r) {
                for (std::size_t c = 0; c < w0; ++c) {
                    if (src[r * w0 + c] > 0) padded[(r + 1) * wp + (c + 1)] = 1;
                }
            }
        } else {
            for (std::size_t z = 0; z < d0; ++z) {
                for (std::size_t r = 0; r < h0; ++r) {
                    for (std::size_t c = 0; c < w0; ++c) {
                        if (src[(z * h0 + r) * w0 + c] > 0) {
                            padded[((z + 1) * hp + (r + 1)) * wp + (c + 1)] = 1;
                        }
                    }
                }
            }
        }
    } else {
        const auto f64 = view_as_const<double>(view);
        if (ndim == 2) {
            for (std::size_t r = 0; r < h0; ++r) {
                for (std::size_t c = 0; c < w0; ++c) {
                    if (f64[r * w0 + c] > 0.0) padded[(r + 1) * wp + (c + 1)] = 1;
                }
            }
        } else {
            for (std::size_t z = 0; z < d0; ++z) {
                for (std::size_t r = 0; r < h0; ++r) {
                    for (std::size_t c = 0; c < w0; ++c) {
                        if (f64[(z * h0 + r) * w0 + c] > 0.0) {
                            padded[((z + 1) * hp + (r + 1)) * wp + (c + 1)] = 1;
                        }
                    }
                }
            }
        }
    }

    const bool volume = (ndim == 3);
    const int workers = slimcv::get_num_threads();
    std::vector<std::ptrdiff_t> hist(volume ? 256 : 16, 0);
    const detail::EulerInput ein{padded.data(), dp, hp, wp};
    detail::euler_counts(ein, volume, hist.data(), workers);

    static const std::int8_t coefs2d_4[16] = {0, 1, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0};
    static const std::int8_t coefs2d_8[16] = {0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, -1, 0};
    static const std::int8_t coefs3d_26[256] = {
        0, 1, 1, 0, 1, 0, -2, -1, 1, -2, 0, -1, 0, -1, -1, 0,
        1, 0, -2, -1, -2, -1, -1, -2, -6, -3, -3, -2, -3, -2, 0, -1,
        1, -2, 0, -1, -6, -3, -3, -2, -2, -1, -1, -2, -3, 0, -2, -1,
        0, -1, -1, 0, -3, -2, 0, -1, -3, 0, -2, -1, 0, 1, 1, 0,
        1, -2, -6, -3, 0, -1, -3, -2, -2, -1, -3, 0, -1, -2, -2, -1,
        0, -1, -3, -2, -1, 0, 0, -1, -3, 0, 0, 1, -2, -1, 1, 0,
        -2, -1, -3, 0, -3, 0, 0, 1, -1, 4, 0, 3, 0, 3, 1, 2,
        -1, -2, -2, -1, -2, -1, 1, 0, 0, 3, 1, 2, 1, 2, 2, 1,
        1, -6, -2, -3, -2, -3, -1, 0, 0, -3, -1, -2, -1, -2, -2, -1,
        -2, -3, -1, 0, -1, 0, 4, 3, -3, 0, 0, 1, 0, 1, 3, 2,
        0, -3, -1, -2, -3, 0, 0, 1, -1, 0, 0, -1, -2, 1, -1, 0,
        -1, -2, -2, -1, 0, 1, 3, 2, -2, 1, -1, 0, 1, 2, 2, 1,
        0, -3, -3, 0, -1, -2, 0, 1, -1, 0, -2, 1, 0, -1, -1, 0,
        -1, -2, 0, 1, -2, -1, 3, 2, -2, 1, 1, 2, -1, 0, 2, 1,
        -1, 0, -2, 1, -2, 1, 1, 2, -2, 3, -1, 2, -1, 2, 0, 1,
        0, -1, -1, 0, -1, 0, 2, 1, -1, 2, 0, 1, 0, 1, 1, 0
    };

    std::vector<std::int8_t> coefs;
    if (!volume) {
        const std::int8_t* src = (connectivity == 1) ? coefs2d_4 : coefs2d_8;
        coefs.assign(src, src + 16);
    } else {
        coefs.assign(coefs3d_26, coefs3d_26 + 256);
        if (connectivity == 1) std::reverse(coefs.begin(), coefs.end());
    }

    std::int64_t out = 0;
    if (detail::euler_weighted(hist.data(), coefs.data(), volume, out, workers)) {
        return static_cast<double>(out);
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < coefs.size(); ++i) {
        sum += static_cast<double>(coefs[i]) * static_cast<double>(hist[i]);
    }
    return volume ? std::floor(0.125 * sum) : sum;
}

double perimeter_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js, int neighborhood) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("`perimeter` supports 2D images only");
    }
    const bool cross = (neighborhood == 4);
    ConstTypedView<std::uint8_t> u8_view;
    const std::uint8_t* u8_ptr = nullptr;
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        u8_ptr = view.as_typed<std::uint8_t>();
    } else {
        u8_view = view_as_const<std::uint8_t>(view);
        u8_ptr = u8_view.data();
    }
    std::array<std::ptrdiff_t, 256> hist{};
    const int workers = slimcv::get_num_threads();
    const std::size_t len = detail::perimeter_counts(u8_ptr, view.shape[0], view.shape[1],
                                                     cross, hist.data(), workers);
    std::array<double, 50> weights{};
    const double s2 = std::sqrt(2.0);
    for (int idx : {5, 7, 15, 17, 25, 27}) weights[idx] = 1.0;
    weights[21] = weights[33] = s2;
    weights[13] = weights[23] = (1.0 + s2) / 2.0;

    if (len == 50) {
        return detail::perimeter_weighted(hist.data(), weights.data(), workers);
    }
    double total = 0.0;
    const std::size_t n = std::min(len, weights.size());
    for (std::size_t i = 0; i < n; ++i) {
        total += static_cast<double>(hist[i]) * weights[i];
    }
    return total;
}

double perimeter_crofton_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js, int directions) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("`perimeter_crofton` supports 2D images only");
    }
    const int workers = slimcv::get_num_threads();
    std::array<std::ptrdiff_t, 16> hist{};
    const detail::CroftonInput cin{view.ptr, to_pixel_type(view.dtype), view.shape[0], view.shape[1]};
    detail::crofton_counts(cin, hist.data(), workers);

    std::array<double, 16> coefs{};
    if (directions == 2) {
        coefs = {0, kPi / 2, 0, 0, 0, kPi / 2, 0, 0,
                 kPi / 2, kPi, 0, 0, kPi / 2, kPi, 0, 0};
    } else {
        const double s2 = std::sqrt(2.0);
        coefs = {0, kPi / 4 * (1 + 1 / s2), kPi / (4 * s2), kPi / (2 * s2),
                 0, kPi / 4 * (1 + 1 / s2), 0, kPi / (4 * s2),
                 kPi / 4, kPi / 2, kPi / (4 * s2), kPi / (4 * s2),
                 kPi / 4, kPi / 2, 0, 0};
    }
    return detail::crofton_perimeter(hist.data(), coefs.data(), workers);
}

double shannon_entropy_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
                            bool has_base, double base) {
    if (has_base && base <= 0.0) {
        throw std::invalid_argument("`base` must be a positive number or `None`.");
    }
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    const int workers = slimcv::get_num_threads();
    const auto counts = detail::shannon_sorted_counts(view.ptr, view.n, to_pixel_type(view.dtype), workers);
    double s = detail::shannon_entropy_counts(counts.data(), counts.size(), workers);
    if (has_base) s /= std::log(base);
    return s;
}

// ---------------------------------------------------------------------------
// find_contours
// ---------------------------------------------------------------------------

std::vector<WasmArray> find_contours_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    bool has_level, double level, bool fully_connected_high, bool positive_orientation_high,
    std::uintptr_t mptr, int mdt, const std::vector<double>& mshape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("find_contours expects a 2D image");
    }
    const std::size_t rows = view.shape[0], cols = view.shape[1];
    ConstTypedView<std::uint8_t> mask_view;
    const std::uint8_t* mask_ptr = nullptr;
    if (mptr != 0) {
        auto mview = WasmInputView::from_wasm_heap(mptr, mdt, mshape_js);
        if (mview.shape != view.shape) {
            throw std::invalid_argument("Mask shape must match image shape");
        }
        if (mview.dtype == WasmDType::Bool || mview.dtype == WasmDType::UInt8) {
            mask_ptr = mview.as_typed<std::uint8_t>();
        } else {
            mask_view = view_as_const<std::uint8_t>(mview);
            mask_ptr = mask_view.data();
        }
    }

    Contours result;
    bool ok = false;
    const ContourOptions opts{level, !has_level, fully_connected_high};
    if (find_contours_shape_supported(rows, cols)) {
        if (view.dtype == WasmDType::Float64) {
            ok = slimcv::find_contours(view.as_typed<double>(), mask_ptr, rows, cols, opts, result);
        } else if (view.dtype == WasmDType::Float32) {
            ok = slimcv::find_contours(view.as_typed<float>(), mask_ptr, rows, cols, opts, result);
        } else if (view.dtype == WasmDType::UInt8) {
            ok = slimcv::find_contours(view.as_typed<std::uint8_t>(), mask_ptr, rows, cols, opts, result);
        }
    }
    if (!ok) {
        const auto f64 = view_as_const<double>(view);
        if (find_contours_shape_supported(rows, cols)) {
            ok = slimcv::find_contours(f64.data(), mask_ptr, rows, cols, opts, result);
        }
        if (!ok) {
            double iso = level;
            if (!has_level && !f64.empty()) {
                const auto [mn, mx] = std::minmax_element(f64.begin(), f64.end());
                iso = 0.5 * (*mn + *mx);
            }
            result = marching_squares_fallback(f64.data(), mask_ptr, rows, cols, iso, fully_connected_high);
        }
    }

    std::vector<WasmArray> out;
    out.reserve(result.size());
    for (auto& c : result) {
        if (positive_orientation_high) std::reverse(c.begin(), c.end());
        WasmArray arr = WasmArray::create<double>({c.size(), 2});
        if (!c.empty()) {
            std::memcpy(arr.bytes.data(), c.data(), c.size() * sizeof(ContourPoint));
        }
        out.push_back(std::move(arr));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Colocalization & Pearson
// ---------------------------------------------------------------------------

double intersection_coeff_wasm(
    std::uintptr_t ptr0, int dt0, const std::vector<double>& shape0_js,
    std::uintptr_t ptr1, int dt1, const std::vector<double>& shape1_js,
    std::uintptr_t mptr, int mdt, const std::vector<double>& mshape_js) {
    auto v0 = WasmInputView::from_wasm_heap(ptr0, dt0, shape0_js);
    auto v1 = WasmInputView::from_wasm_heap(ptr1, dt1, shape1_js);
    if (v0.shape != v1.shape) throw std::invalid_argument("Input images must have the same dimensions.");

    auto make_binary = [](const WasmInputView& iv, const char* name) {
        std::vector<std::uint8_t> bin(iv.n);
        if (iv.dtype == WasmDType::Bool) {
            const auto* p = iv.as_typed<std::uint8_t>();
            for (std::size_t i = 0; i < iv.n; ++i) bin[i] = p[i] ? 1 : 0;
            return bin;
        }
        const auto st = slimcv::wasm::c_ptrdiff_byte_strides(iv.shape, dtype_size(iv.dtype));
        ColocView cv;
        cv.data = iv.ptr;
        cv.allocation = iv.ptr;
        cv.allocation_bytes = iv.n * dtype_size(iv.dtype);
        cv.shape = {iv.shape.data(), iv.shape.size()};
        cv.strides = {st.data(), st.size()};
        cv.type = to_coloc_type(iv.dtype);
        const auto pred = coloc_binary_valid(cv);
        if (!pred.value) {
            throw std::invalid_argument(std::string(name) + " array is not of dtype boolean or contains values other than 0 and 1");
        }
        const auto ord = coloc_keep_order(cv);
        coloc_binary_into(cv, ord, ColocBuffer{bin.data(), bin.size()});
        return bin;
    };

    auto b0 = make_binary(v0, "image0_mask");
    auto b1 = make_binary(v1, "image1_mask");
    std::vector<std::uint8_t> mask_bin;
    if (mptr != 0) {
        auto mv = WasmInputView::from_wasm_heap(mptr, mdt, mshape_js);
        if (mv.shape != v0.shape) throw std::invalid_argument("Input images must have the same dimensions.");
        mask_bin = make_binary(mv, "mask");
    }

    std::size_t total = 0, joint = 0;
    for (std::size_t i = 0; i < v0.n; ++i) {
        if (!mask_bin.empty() && mask_bin[i] == 0) continue;
        if (b0[i]) {
            ++total;
            if (b1[i]) ++joint;
        }
    }
    return total == 0 ? 0.0 : static_cast<double>(joint) / static_cast<double>(total);
}

double manders_coloc_coeff_wasm(
    std::uintptr_t ptr0, int dt0, const std::vector<double>& shape0_js,
    std::uintptr_t ptr1, int dt1, const std::vector<double>& shape1_js,
    std::uintptr_t mptr, int mdt, const std::vector<double>& mshape_js) {
    auto v0 = WasmInputView::from_wasm_heap(ptr0, dt0, shape0_js);
    auto v1 = WasmInputView::from_wasm_heap(ptr1, dt1, shape1_js);
    if (v0.shape != v1.shape) throw std::invalid_argument("Input images must have the same dimensions.");

    const auto img0 = view_as_const<double>(v0);
    const auto st1 = slimcv::wasm::c_ptrdiff_byte_strides(v1.shape, dtype_size(v1.dtype));
    std::vector<std::uint8_t> b1(v1.n);
    if (v1.dtype == WasmDType::Bool) {
        const auto* p = v1.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < v1.n; ++i) b1[i] = p[i] ? 1 : 0;
    } else {
        ColocView cv1{v1.ptr, v1.ptr, v1.n * dtype_size(v1.dtype),
                      {v1.shape.data(), v1.shape.size()}, {st1.data(), st1.size()},
                      to_coloc_type(v1.dtype), false};
        if (!coloc_binary_valid(cv1).value) {
            throw std::invalid_argument("image1_mask array must be binary");
        }
        coloc_binary_into(cv1, coloc_keep_order(cv1), ColocBuffer{b1.data(), b1.size()});
    }

    const MandersMask mask(mptr, mdt, mshape_js, v0.shape);
    const std::uint8_t* mask_ptr = mask.data();

    std::vector<double> sel0_owned;
    std::vector<std::uint8_t> sel1_owned;
    const double* sel0_ptr = nullptr;
    const std::uint8_t* sel1_ptr = nullptr;
    std::size_t cnt = 0;
    if (!mask_ptr) {
        sel0_ptr = img0.data();
        sel1_ptr = b1.data();
        cnt = v0.n;
    } else {
        for (std::size_t i = 0; i < v0.n; ++i) {
            if (mask_ptr[i]) {
                sel0_owned.push_back(img0[i]);
                sel1_owned.push_back(b1[i]);
            }
        }
        sel0_ptr = sel0_owned.data();
        sel1_ptr = sel1_owned.data();
        cnt = sel0_owned.size();
    }
    if (cnt == 0) return 0.0;

    const std::vector<std::size_t> flat_shape{cnt};
    const std::vector<std::ptrdiff_t> flat_st_f64{static_cast<std::ptrdiff_t>(sizeof(double))};
    const std::vector<std::ptrdiff_t> flat_st_b{1};
    ColocView cv0{sel0_ptr, sel0_ptr, cnt * sizeof(double),
                  {flat_shape.data(), 1}, {flat_st_f64.data(), 1}, ColocType::float64, false};
    ColocView cv1{sel1_ptr, sel1_ptr, cnt,
                  {flat_shape.data(), 1}, {flat_st_b.data(), 1}, ColocType::boolean, false};

    if (coloc_min_negative(cv0).value) {
        throw std::invalid_argument("image contains negative values");
    }

    try {
        const ColocReductionPlan plan{ColocProfile::numpy_254, 8192};
        const double total = scalar_from_coloc(coloc_sum(cv0, plan));
        if (total == 0.0) return 0.0;
        std::vector<double> prod(cnt);
        unsigned fp = 0;
        coloc_multiply_into(cv0, cv1, coloc_keep_order(cv0),
                            ColocBuffer{prod.data(), cnt * sizeof(double)}, fp);
        ColocView cvp{prod.data(), prod.data(), cnt * sizeof(double),
                      {flat_shape.data(), 1}, {flat_st_f64.data(), 1}, ColocType::float64, false};
        const double joint = scalar_from_coloc(coloc_sum(cvp, plan));
        return joint / total;
    } catch (const ColocProviderRequired&) {
        double total = 0.0, joint = 0.0;
        for (std::size_t i = 0; i < cnt; ++i) {
            total += sel0_ptr[i];
            if (sel1_ptr[i]) joint += sel0_ptr[i];
        }
        return total == 0.0 ? 0.0 : joint / total;
    }
}

double manders_overlap_coeff_wasm(
    std::uintptr_t ptr0, int dt0, const std::vector<double>& shape0_js,
    std::uintptr_t ptr1, int dt1, const std::vector<double>& shape1_js,
    std::uintptr_t mptr, int mdt, const std::vector<double>& mshape_js) {
    auto v0 = WasmInputView::from_wasm_heap(ptr0, dt0, shape0_js);
    auto v1 = WasmInputView::from_wasm_heap(ptr1, dt1, shape1_js);
    if (v0.shape != v1.shape) throw std::invalid_argument("Input images must have the same dimensions.");

    const auto img0 = view_as_const<double>(v0);
    const auto img1 = view_as_const<double>(v1);
    const MandersMask mask(mptr, mdt, mshape_js, v0.shape);
    const std::uint8_t* mask_ptr = mask.data();

    std::vector<double> s0_owned, s1_owned;
    const double* s0_ptr = nullptr;
    const double* s1_ptr = nullptr;
    std::size_t cnt = 0;
    if (!mask_ptr) {
        s0_ptr = img0.data();
        s1_ptr = img1.data();
        cnt = v0.n;
    } else {
        for (std::size_t i = 0; i < v0.n; ++i) {
            if (mask_ptr[i]) {
                s0_owned.push_back(img0[i]);
                s1_owned.push_back(img1[i]);
            }
        }
        s0_ptr = s0_owned.data();
        s1_ptr = s1_owned.data();
        cnt = s0_owned.size();
    }

    const std::vector<std::size_t> flat_shape{cnt};
    const std::vector<std::ptrdiff_t> flat_st{static_cast<std::ptrdiff_t>(sizeof(double))};
    ColocView cv0{s0_ptr, s0_ptr, cnt * sizeof(double),
                  {flat_shape.data(), 1}, {flat_st.data(), 1}, ColocType::float64, false};
    ColocView cv1{s1_ptr, s1_ptr, cnt * sizeof(double),
                  {flat_shape.data(), 1}, {flat_st.data(), 1}, ColocType::float64, false};

    if (coloc_min_negative(cv0).value) throw std::invalid_argument("image0 contains negative values");
    if (coloc_min_negative(cv1).value) throw std::invalid_argument("image1 contains negative values");

    try {
        const ColocReductionPlan plan{ColocProfile::numpy_254, 8192};
        std::vector<double> tmp(cnt);
        unsigned fp = 0;
        const auto ord = coloc_keep_order(cv0);
        ColocView cvt{tmp.data(), tmp.data(), cnt * sizeof(double),
                      {flat_shape.data(), 1}, {flat_st.data(), 1}, ColocType::float64, false};

        coloc_square_into(cv0, ord, ColocBuffer{tmp.data(), cnt * sizeof(double)}, fp);
        const double sq0 = scalar_from_coloc(coloc_sum(cvt, plan));
        coloc_square_into(cv1, ord, ColocBuffer{tmp.data(), cnt * sizeof(double)}, fp);
        const double sq1 = scalar_from_coloc(coloc_sum(cvt, plan));
        coloc_multiply_into(cv0, cv1, ord, ColocBuffer{tmp.data(), cnt * sizeof(double)}, fp);
        const double num = scalar_from_coloc(coloc_sum(cvt, plan));
        return num / std::sqrt(sq0 * sq1);
    } catch (const ColocProviderRequired&) {
        double sq0 = 0.0, sq1 = 0.0, num = 0.0;
        for (std::size_t i = 0; i < cnt; ++i) {
            sq0 += s0_ptr[i] * s0_ptr[i];
            sq1 += s1_ptr[i] * s1_ptr[i];
            num += s0_ptr[i] * s1_ptr[i];
        }
        return num / std::sqrt(sq0 * sq1);
    }
}

PearsonResultBox pearson_corr_coeff_wasm(
    std::uintptr_t ptr0, int dt0, const std::vector<double>& shape0_js,
    std::uintptr_t ptr1, int dt1, const std::vector<double>& shape1_js,
    std::uintptr_t mptr, int mdt, const std::vector<double>& mshape_js) {
    auto v0 = WasmInputView::from_wasm_heap(ptr0, dt0, shape0_js);
    auto v1 = WasmInputView::from_wasm_heap(ptr1, dt1, shape1_js);
    if (v0.shape != v1.shape) throw std::invalid_argument("Input images must have the same dimensions.");

    const auto a0 = view_as_const<double>(v0);
    const auto a1 = view_as_const<double>(v1);
    ConstTypedView<std::uint8_t> mask_view;
    const std::uint8_t* mask_ptr = nullptr;
    if (mptr != 0) {
        auto mv = WasmInputView::from_wasm_heap(mptr, mdt, mshape_js);
        if (mv.shape != v0.shape) throw std::invalid_argument("Mask shape must match image shape.");
        if (mv.dtype == WasmDType::Bool || mv.dtype == WasmDType::UInt8) {
            mask_ptr = mv.as_typed<std::uint8_t>();
        } else {
            mask_view = view_as_const<std::uint8_t>(mv);
            mask_ptr = mask_view.data();
        }
    }

    PearsonResult pres;
    if (slimcv::pearson_corr_coeff(a0.data(), a1.data(), mask_ptr, v0.n, pres,
                                      {pearson_beta_tail_eval, nullptr})) {
        return {pres.correlation, pres.p_value};
    }

    // General Pearson fallback for |r| > 0.95, constant arrays, or large arrays
    double s0 = 0.0, s1 = 0.0;
    std::size_t sel = 0;
    for (std::size_t i = 0; i < v0.n; ++i) {
        if (mask_ptr && !mask_ptr[i]) continue;
        s0 += a0[i];
        s1 += a1[i];
        ++sel;
    }
    if (sel < 2) {
        return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    }
    const double n = static_cast<double>(sel);
    const double m0 = s0 / n, m1 = s1 / n;
    double ss0 = 0.0, ss1 = 0.0, cov = 0.0;
    for (std::size_t i = 0; i < v0.n; ++i) {
        if (mask_ptr && !mask_ptr[i]) continue;
        const double d0 = a0[i] - m0;
        const double d1 = a1[i] - m1;
        ss0 += d0 * d0;
        ss1 += d1 * d1;
        cov += d0 * d1;
    }
    if (ss0 == 0.0 || ss1 == 0.0) {
        return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    }
    double r = cov / std::sqrt(ss0 * ss1);
    r = std::clamp(r, -1.0, 1.0);
    double p = 1.0;
    if (sel == 2) {
        p = 1.0;
    } else if (std::abs(r) >= 1.0) {
        p = 0.0;
    } else {
        const double ab = 0.5 * n - 1.0;
        p = slimcv::wasm::math::regularized_beta<slimcv::wasm::math::BetaPolicy::pearson>(ab, ab, 0.5 * (1.0 - std::abs(r)));
        p = std::clamp(p, 0.0, 1.0);
    }
    return {r, p};
}

// ---------------------------------------------------------------------------
// Marching cubes & mesh_surface_area
// ---------------------------------------------------------------------------

MarchingCubesResult marching_cubes_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    bool has_level, double level,
    const std::vector<double>& spacing, bool gradient_descent,
    std::size_t step_size, bool allow_degenerate, bool classic,
    std::uintptr_t mptr, int mdt, const std::vector<double>& mshape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 3 || view.shape[0] < 2 || view.shape[1] < 2 || view.shape[2] < 2) {
        throw std::invalid_argument("Input volume should be a 3D array at least 2x2x2");
    }
    if (spacing.size() != 3) throw std::invalid_argument("spacing must consist of three floats");
    if (step_size < 1) throw std::invalid_argument("step_size must be at least one");

    const auto f32 = view_as_const<float>(view);
    const auto [mn_it, mx_it] = std::minmax_element(f32.begin(), f32.end());
    const double mn = static_cast<double>(*mn_it), mx = static_cast<double>(*mx_it);
    if (!std::isfinite(mn) || !std::isfinite(mx)) {
        throw std::invalid_argument("Volume contains non-finite values");
    }
    const double iso = has_level ? level : 0.5 * (mn + mx);
    if (iso < mn || iso > mx) {
        throw std::invalid_argument("Surface level must be within volume data range.");
    }

    ConstTypedView<std::uint8_t> mask_view;
    const std::uint8_t* mask_ptr = nullptr;
    if (mptr != 0) {
        auto mview = WasmInputView::from_wasm_heap(mptr, mdt, mshape_js);
        if (mview.shape != view.shape) throw std::invalid_argument("volume and mask must have the same shape.");
        if (mview.dtype == WasmDType::Bool || mview.dtype == WasmDType::UInt8) {
            mask_ptr = mview.as_typed<std::uint8_t>();
        } else {
            mask_view = view_as_const<std::uint8_t>(mview);
            mask_ptr = mask_view.data();
        }
    }

    auto mesh = slimcv::marching_cubes(
        f32.data(), {view.shape[0], view.shape[1], view.shape[2]},
        iso, step_size, classic, mask_ptr);
    if (mesh.vertices.empty()) {
        throw std::runtime_error("No surface found at the given iso value.");
    }

    // Reorder (x, y, z) -> (z, y, x), scale by spacing, and reverse faces if descent
    for (auto& v : mesh.vertices) {
        std::swap(v[0], v[2]);
        v[0] *= static_cast<float>(spacing[0]);
        v[1] *= static_cast<float>(spacing[1]);
        v[2] *= static_cast<float>(spacing[2]);
    }
    for (auto& n : mesh.normals) {
        std::swap(n[0], n[2]);
    }
    if (gradient_descent) {
        for (auto& f : mesh.faces) {
            std::swap(f[0], f[2]);
        }
    }

    if (!allow_degenerate) {
        const std::size_t vcount = mesh.vertices.size();
        std::vector<std::size_t> rep(vcount);
        std::iota(rep.begin(), rep.end(), 0);
        std::vector<std::array<std::int32_t, 3>> kept;
        kept.reserve(mesh.faces.size());
        for (const auto& face : mesh.faces) {
            bool valid = true;
            for (int i = 0; i < 2; ++i) {
                const std::size_t a = static_cast<std::size_t>(face[i]);
                for (int j = i + 1; j < 3; ++j) {
                    const std::size_t b = static_cast<std::size_t>(face[j]);
                    if (mesh.vertices[a] == mesh.vertices[b]) {
                        const std::size_t m = std::min(rep[a], rep[b]);
                        rep[a] = rep[b] = m;
                        valid = false;
                    }
                }
            }
            if (valid) kept.push_back(face);
        }
        std::vector<std::int32_t> compact(vcount);
        std::vector<std::array<float, 3>> out_v, out_n;
        std::vector<float> out_val;
        for (std::size_t i = 0; i < vcount; ++i) {
            if (rep[i] == i) {
                out_v.push_back(mesh.vertices[i]);
                out_n.push_back(mesh.normals[i]);
                out_val.push_back(mesh.values[i]);
            }
            compact[i] = static_cast<std::int32_t>(out_v.size()) - 1;
        }
        for (auto& f : kept) {
            f[0] = compact[rep[static_cast<std::size_t>(f[0])]];
            f[1] = compact[rep[static_cast<std::size_t>(f[1])]];
            f[2] = compact[rep[static_cast<std::size_t>(f[2])]];
        }
        mesh.vertices = std::move(out_v);
        mesh.normals = std::move(out_n);
        mesh.values = std::move(out_val);
        mesh.faces = std::move(kept);
    }

    WasmArray verts_arr = WasmArray::create<float>({mesh.vertices.size(), 3});
    WasmArray faces_arr = WasmArray::create<std::int32_t>({mesh.faces.size(), 3});
    WasmArray norms_arr = WasmArray::create<float>({mesh.normals.size(), 3});
    WasmArray vals_arr = WasmArray::create<float>({mesh.values.size()});
    if (!mesh.vertices.empty()) {
        std::memcpy(verts_arr.bytes.data(), mesh.vertices.data(), mesh.vertices.size() * 3 * sizeof(float));
        std::memcpy(norms_arr.bytes.data(), mesh.normals.data(), mesh.normals.size() * 3 * sizeof(float));
        std::memcpy(vals_arr.bytes.data(), mesh.values.data(), mesh.values.size() * sizeof(float));
    }
    if (!mesh.faces.empty()) {
        std::memcpy(faces_arr.bytes.data(), mesh.faces.data(), mesh.faces.size() * 3 * sizeof(std::int32_t));
    }
    return {std::move(verts_arr), std::move(faces_arr), std::move(norms_arr), std::move(vals_arr)};
}

double mesh_surface_area_wasm(
    std::uintptr_t vptr, int vdt, const std::vector<double>& vshape_js,
    std::uintptr_t fptr, int fdt, const std::vector<double>& fshape_js) {
    auto vview = WasmInputView::from_wasm_heap(vptr, vdt, vshape_js);
    auto fview = WasmInputView::from_wasm_heap(fptr, fdt, fshape_js);
    if (vview.shape.size() != 2 || vview.shape[1] != 3 || fview.shape.size() != 2 || fview.shape[1] < 3) {
        throw std::invalid_argument("mesh_surface_area expects verts (V, 3) and faces (F, K>=3)");
    }
    const std::size_t V = vview.shape[0];
    const std::size_t F = fview.shape[0];
    const std::size_t K = fview.shape[1];
    if (F == 0) return 0.0;

    const auto faces = view_as_const<std::int64_t>(fview);
    const bool use_f32 = (vview.dtype == WasmDType::Float32);
    const int workers = slimcv::get_num_threads();

    if (use_f32) {
        const float* v = vview.as_typed<float>();
        std::vector<float> gathered(F * K * 3);
        for (std::size_t f = 0; f < F; ++f) {
            for (std::size_t k = 0; k < K; ++k) {
                std::int64_t idx = faces[f * K + k];
                if (idx < 0) idx += static_cast<std::int64_t>(V);
                if (idx < 0 || static_cast<std::size_t>(idx) >= V) {
                    throw std::out_of_range("face vertex index out of bounds");
                }
                std::memcpy(&gathered[(f * K + k) * 3], &v[static_cast<std::size_t>(idx) * 3], 3 * sizeof(float));
            }
        }
        try {
            const detail::MeshAreaInput min{gathered.data(), ColocType::float32, F, K};
            const ColocReductionPlan plan{ColocProfile::numpy_254, 8192};
            return scalar_from_coloc(detail::mesh_surface_area(min, plan, workers)) * 0.5;
        } catch (const ColocProviderRequired&) {
            // Fall through to double calculation
        }
    }

    const auto v64 = view_as_const<double>(vview);
    std::vector<double> gathered(F * K * 3);
    for (std::size_t f = 0; f < F; ++f) {
        for (std::size_t k = 0; k < K; ++k) {
            std::int64_t idx = faces[f * K + k];
            if (idx < 0) idx += static_cast<std::int64_t>(V);
            if (idx < 0 || static_cast<std::size_t>(idx) >= V) {
                throw std::out_of_range("face vertex index out of bounds");
            }
            std::memcpy(&gathered[(f * K + k) * 3], &v64[static_cast<std::size_t>(idx) * 3], 3 * sizeof(double));
        }
    }
    try {
        const detail::MeshAreaInput min{gathered.data(), ColocType::float64, F, K};
        const ColocReductionPlan plan{ColocProfile::numpy_254, 8192};
        return scalar_from_coloc(detail::mesh_surface_area(min, plan, workers)) * 0.5;
    } catch (const ColocProviderRequired&) {
        double sum = 0.0;
        for (std::size_t f = 0; f < F; ++f) {
            const double* p0 = &gathered[f * K * 3];
            const double* p1 = &gathered[(f * K + 1) * 3];
            const double* p2 = &gathered[(f * K + 2) * 3];
            const double ax = p0[0] - p1[0], ay = p0[1] - p1[1], az = p0[2] - p1[2];
            const double bx = p0[0] - p2[0], by = p0[1] - p2[1], bz = p0[2] - p2[2];
            const double cx = ay * bz - az * by;
            const double cy = az * bx - ax * bz;
            const double cz = ax * by - ay * bx;
            sum += std::sqrt(cx * cx + cy * cy + cz * cz);
        }
        return sum * 0.5;
    }
}

// ---------------------------------------------------------------------------
// profile_line
// ---------------------------------------------------------------------------

WasmArray profile_line_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
    double src_r, double src_c, double dst_r, double dst_c,
    int linewidth, int order, const std::string& mode, double cval) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument("profile_line expects 2D or 3D image");
    }
    if (order < 0) {
        order = (view.dtype == WasmDType::Bool) ? 0 : 1;
    }
    if (order < 0 || order > 5) {
        throw std::invalid_argument("Spline interpolation order has to be in the range 0-5.");
    }
    if (view.dtype == WasmDType::Bool && order != 0) {
        throw std::invalid_argument("Input image dtype is bool; set order=0 or cast image.");
    }
    if (linewidth < 1) {
        throw std::invalid_argument("linewidth must be >= 1");
    }

    const std::size_t H = view.shape[0], W = view.shape[1];
    if (H == 0 || W == 0) {
        throw std::invalid_argument("profile_line cannot sample an empty image dimension");
    }
    const std::size_t C = (view.shape.size() == 3) ? view.shape[2] : 1;
    const GaussianBorder border = parse_gaussian_border(mode);

    const double d_row = dst_r - src_r;
    const double d_col = dst_c - src_c;
    const double theta = std::atan2(d_row, d_col);
    const std::size_t length = static_cast<std::size_t>(std::ceil(std::hypot(d_row, d_col) + 1.0));
    const double col_width = (linewidth - 1) * std::sin(-theta) / 2.0;
    const double row_width = (linewidth - 1) * std::cos(theta) / 2.0;

    std::vector<double> line_row(length), line_col(length);
    for (std::size_t i = 0; i < length; ++i) {
        const double t = (length > 1) ? static_cast<double>(i) / static_cast<double>(length - 1) : 0.0;
        line_row[i] = src_r + t * d_row;
        line_col[i] = src_c + t * d_col;
    }

    const std::size_t lw = static_cast<std::size_t>(linewidth);
    const std::size_t sample_count = length * lw;
    std::vector<double> coords(2 * sample_count);
    const int workers = slimcv::get_num_threads();
    if (!detail::profile_coordinates_into(line_row.data(), line_col.data(), length, lw,
                                          row_width, col_width, coords.data(), workers)) {
        for (std::size_t i = 0; i < length; ++i) {
            for (std::size_t j = 0; j < lw; ++j) {
                const double t = (lw > 1) ? static_cast<double>(j) / static_cast<double>(lw - 1) : 0.0;
                coords[i * lw + j] = (line_row[i] - row_width) + t * (2.0 * row_width);
                coords[sample_count + i * lw + j] = (line_col[i] - col_width) + t * (2.0 * col_width);
            }
        }
    }

    auto sample_plane_f64 = [&](const double* plane) {
        std::vector<double> out(sample_count);
        if (order <= 1) {
            const detail::ProfileInput pin{plane, PixelType::float64, H, W};
            if (detail::profile_sample(pin, coords.data(), sample_count, out.data(),
                                       order, border, cval, workers)) {
                return out;
            }
        }
        std::vector<double> coeffs(H * W);
        if (order >= 2) {
            detail::spline_filter_into(plane, coeffs.data(), {H, W}, order, border);
        } else {
            std::memcpy(coeffs.data(), plane, H * W * sizeof(double));
        }
        const std::ptrdiff_t hi = static_cast<std::ptrdiff_t>(H);
        const std::ptrdiff_t wi = static_cast<std::ptrdiff_t>(W);
        for (std::size_t k = 0; k < sample_count; ++k) {
            const double rr = coords[k];
            const double cc = coords[sample_count + k];
            if (order == 0) {
                const std::ptrdiff_t r0 = map_border_index(static_cast<std::ptrdiff_t>(std::floor(rr + 0.5)), hi, border);
                const std::ptrdiff_t c0 = map_border_index(static_cast<std::ptrdiff_t>(std::floor(cc + 0.5)), wi, border);
                out[k] = (r0 < 0 || c0 < 0) ? cval : coeffs[static_cast<std::size_t>(r0) * W + static_cast<std::size_t>(c0)];
            } else {
                const auto wr = detail::spline_weights(rr, order);
                const auto wc = detail::spline_weights(cc, order);
                const std::ptrdiff_t r_start = static_cast<std::ptrdiff_t>(
                    std::floor((order & 1) ? rr : (rr + 0.5))) - (order / 2);
                const std::ptrdiff_t c_start = static_cast<std::ptrdiff_t>(
                    std::floor((order & 1) ? cc : (cc + 0.5))) - (order / 2);
                double acc = 0.0;
                for (int dr = 0; dr <= order; ++dr) {
                    const std::ptrdiff_t ri = map_border_index(r_start + dr, hi, border);
                    for (int dc = 0; dc <= order; ++dc) {
                        const std::ptrdiff_t ci = map_border_index(c_start + dc, wi, border);
                        const double val = (ri < 0 || ci < 0)
                            ? cval
                            : coeffs[static_cast<std::size_t>(ri) * W + static_cast<std::size_t>(ci)];
                        acc += wr[static_cast<std::size_t>(dr)] * wc[static_cast<std::size_t>(dc)] * val;
                    }
                }
                out[k] = acc;
            }
        }
        return out;
    };

    const bool is_3d = (view.shape.size() == 3);
    const std::vector<std::size_t> out_shape = is_3d
        ? std::vector<std::size_t>{length, lw, C}
        : std::vector<std::size_t>{length, lw};

    // Use native typed output for bool / uint8 / float32 when order <= 1
    if (!is_3d && order <= 1 && (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8 ||
                                 view.dtype == WasmDType::Float32 || view.dtype == WasmDType::Float64)) {
        WasmArray sampled(view.dtype, {length, lw});
        const detail::ProfileInput pin{view.ptr, to_pixel_type(view.dtype), H, W};
        if (detail::profile_sample(pin, coords.data(), sample_count, sampled.bytes.data(),
                                   order, border, cval, workers)) {
            // Flip along axis 1 (columns of linewidth)
            const std::size_t b = dtype_size(view.dtype);
            WasmArray out(view.dtype, {length, lw});
            for (std::size_t i = 0; i < length; ++i) {
                for (std::size_t j = 0; j < lw; ++j) {
                    std::memcpy(out.bytes.data() + (i * lw + j) * b,
                                sampled.bytes.data() + (i * lw + (lw - 1 - j)) * b, b);
                }
            }
            return out;
        }
    }

    const auto full_f64 = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>(out_shape);
    double* dst = out.mut_ptr<double>();
    for (std::size_t ch = 0; ch < C; ++ch) {
        std::vector<double> plane(H * W);
        if (!is_3d) {
            std::memcpy(plane.data(), full_f64.data(), H * W * sizeof(double));
        } else {
            for (std::size_t idx = 0; idx < H * W; ++idx) {
                plane[idx] = full_f64[idx * C + ch];
            }
        }
        const auto sampled = sample_plane_f64(plane.data());
        for (std::size_t i = 0; i < length; ++i) {
            for (std::size_t j = 0; j < lw; ++j) {
                const double val = sampled[i * lw + (lw - 1 - j)];
                if (!is_3d) {
                    dst[i * lw + j] = val;
                } else {
                    dst[(i * lw + j) * C + ch] = val;
                }
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// label
// ---------------------------------------------------------------------------

static std::size_t label_bool_2d_simd(const std::uint8_t* keys, std::int32_t* output,
                                      std::size_t rows, std::size_t width,
                                      std::uint8_t bg_val, bool diagonal) {
    const std::size_t count = rows * width;
    if (count == 0) return 0;

    thread_local std::vector<std::uint32_t> tls_forest;
    if (tls_forest.size() < count + 1) tls_forest.resize(count + 1);
    std::uint32_t* const forest = tls_forest.data();
    forest[0] = 0;

    const bool bg_is_1 = (bg_val != 0);
    auto find_root = [forest](std::uint32_t node) noexcept -> std::uint32_t {
        while (forest[node] != node) {
            forest[node] = forest[forest[node]];
            node = forest[node];
        }
        return node;
    };
    auto unite = [&find_root, forest](std::uint32_t a, std::uint32_t b) noexcept {
        a = find_root(a);
        b = find_root(b);
        if (a < b) forest[b] = a;
        else if (b < a) forest[a] = b;
    };

#ifdef __wasm_simd128__
    const v128_t vzero8 = wasm_i8x16_splat(0);
#endif

    for (std::size_t y = 0; y < rows; ++y) {
        const std::uint8_t* const row_keys = keys + y * width;
        std::int32_t* const row_ids = output + y * width;
        const std::int32_t* const prev_ids = y > 0 ? row_ids - width : nullptr;
        for (std::size_t x = 0; x < width;) {
            const bool fg = ((row_keys[x] != 0) != bg_is_1);
            std::size_t end = x + 1;
            const std::size_t quick = std::min(width, x + 4);
            while (end < quick && ((row_keys[end] != 0) != bg_is_1) == fg) ++end;
#ifdef __wasm_simd128__
            if (end == x + 4) {
                const std::uint32_t flip = (fg == bg_is_1) ? 0xFFFFu : 0u;
                while (end + 16 <= width) {
                    const v128_t v = wasm_v128_load(row_keys + end);
                    const std::uint32_t eqz = static_cast<std::uint32_t>(
                        wasm_i8x16_bitmask(wasm_i8x16_eq(v, vzero8)));
                    const std::uint32_t mismatch = eqz ^ flip;
                    if (mismatch != 0u) {
                        end += static_cast<std::size_t>(__builtin_ctz(mismatch));
                        break;
                    }
                    end += 16;
                }
            }
#endif
            while (end < width && ((row_keys[end] != 0) != bg_is_1) == fg) ++end;

            if (!fg) {
                std::size_t j = x;
#ifdef __wasm_simd128__
                while (j + 4 <= end) {
                    wasm_v128_store(row_ids + j, vzero8);
                    j += 4;
                }
#endif
                while (j < end) row_ids[j++] = 0;
            } else {
                const std::uint32_t id = static_cast<std::uint32_t>(y * width + x + 1);
                const std::int32_t id_s = static_cast<std::int32_t>(id);
                forest[id] = id;
                std::size_t j = x;
#ifdef __wasm_simd128__
                if (j + 4 <= end) {
                    const v128_t vid = wasm_i32x4_splat(id_s);
                    while (j + 4 <= end) {
                        wasm_v128_store(row_ids + j, vid);
                        j += 4;
                    }
                }
#endif
                while (j < end) row_ids[j++] = id_s;

                if (prev_ids) {
                    std::size_t left = x - static_cast<std::size_t>(diagonal && x > 0);
                    const std::size_t right = end + static_cast<std::size_t>(diagonal && end < width);
                    while (left < right) {
                        const std::uint32_t prev = static_cast<std::uint32_t>(prev_ids[left]);
                        if (prev == 0) {
                            ++left;
#ifdef __wasm_simd128__
                            while (left + 4 <= right &&
                                   !wasm_v128_any_true(wasm_v128_load(prev_ids + left))) {
                                left += 4;
                            }
#endif
                            while (left < right && prev_ids[left] == 0) ++left;
                            continue;
                        }
                        if (forest[id] == id) {
                            forest[id] = find_root(prev);
                        } else if (prev != forest[id]) {
                            unite(id, prev);
                        }
                        ++left;
#ifdef __wasm_simd128__
                        if (left + 4 <= right && static_cast<std::uint32_t>(prev_ids[left]) == prev) {
                            const v128_t vprev = wasm_i32x4_splat(static_cast<std::int32_t>(prev));
                            while (left + 4 <= right &&
                                   wasm_i32x4_bitmask(
                                       wasm_i32x4_eq(wasm_v128_load(prev_ids + left), vprev)) == 0xFu) {
                                left += 4;
                            }
                        }
#endif
                        while (left < right && static_cast<std::uint32_t>(prev_ids[left]) == prev) ++left;
                    }
                }
            }
            x = end;
        }
    }

    std::uint32_t number = 0;
    std::size_t i = 0;
    while (i < count) {
        const std::uint32_t id = static_cast<std::uint32_t>(output[i]);
        if (id == 0) {
            ++i;
#ifdef __wasm_simd128__
            while (i + 4 <= count && !wasm_v128_any_true(wasm_v128_load(output + i))) {
                i += 4;
            }
#endif
            while (i < count && output[i] == 0) ++i;
            continue;
        }
        if (id == i + 1) {
            forest[id] = (forest[id] == id) ? ++number : forest[forest[id]];
        }
        const std::int32_t resolved = static_cast<std::int32_t>(forest[id]);
        output[i++] = resolved;
#ifdef __wasm_simd128__
        if (i + 4 <= count && static_cast<std::uint32_t>(output[i]) == id) {
            const v128_t vid = wasm_i32x4_splat(static_cast<std::int32_t>(id));
            const v128_t vres = wasm_i32x4_splat(resolved);
            while (i + 4 <= count &&
                   wasm_i32x4_bitmask(wasm_i32x4_eq(wasm_v128_load(output + i), vid)) == 0xFu) {
                wasm_v128_store(output + i, vres);
                i += 4;
            }
        }
#endif
        while (i < count && static_cast<std::uint32_t>(output[i]) == id) {
            output[i++] = resolved;
        }
    }
    return number;
}

LabelResult label_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js,
                       bool has_bg, double bg, int connectivity) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    const std::size_t ndim = view.shape.size();
    if (ndim < 1 || ndim > 3) {
        throw std::invalid_argument("Only for images of dimension 1-3 are supported");
    }
    int conn = connectivity <= 0 ? static_cast<int>(ndim) : connectivity;
    if (conn < 1 || conn > static_cast<int>(ndim)) {
        throw std::invalid_argument("Connectivity out of range");
    }

    const bool is_bool = (view.dtype == WasmDType::Bool);
    if (is_bool) {
        const std::uint8_t bg_val = (has_bg && bg == 1.0) ? 1 : 0;
        const auto* src = view.as_typed<std::uint8_t>();
        WasmArray out = WasmArray::create<std::int32_t>(view.shape);
        if (ndim == 2 && view.n > 0 &&
            view.n < static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            const std::size_t num = label_bool_2d_simd(
                src, out.mut_ptr<std::int32_t>(), view.shape[0], view.shape[1],
                bg_val, conn == 2);
            return {std::move(out), static_cast<double>(num)};
        }
        bool canonical = true;
        std::size_t i = 0;
#ifdef __wasm_simd128__
        const v128_t vones = wasm_u8x16_splat(1);
        for (; i + 16 <= view.n; i += 16) {
            if (wasm_v128_any_true(wasm_u8x16_gt(wasm_v128_load(src + i), vones))) {
                canonical = false;
                break;
            }
        }
#endif
        if (canonical) {
            for (; i < view.n; ++i) {
                if (src[i] > 1) {
                    canonical = false;
                    break;
                }
            }
        }
        if (canonical) {
            const std::size_t num = slimcv::components_label_bool_into(
                src, out.mut_ptr<std::int32_t>(), false, view.shape, bg_val, conn);
            return {std::move(out), static_cast<double>(num)};
        }
        std::vector<std::uint8_t> prep(view.n);
        for (std::size_t j = 0; j < view.n; ++j) prep[j] = src[j] ? 1 : 0;
        const std::size_t num = slimcv::components_label_bool_into(
            prep.data(), out.mut_ptr<std::int32_t>(), false, view.shape, bg_val, conn);
        return {std::move(out), static_cast<double>(num)};
    }

    const std::vector<std::ptrdiff_t> st = slimcv::wasm::c_ptrdiff_byte_strides(view.shape, dtype_size(view.dtype));
    ComponentsView cv;
    cv.data = view.ptr;
    cv.type = to_pixel_type(view.dtype);
    cv.shape = view.shape;
    cv.strides = st;
    std::vector<std::intptr_t> prep(view.n);
    slimcv::components_prepare_index_into(cv, prep.data());
    const std::intptr_t bg_val = has_bg ? static_cast<std::intptr_t>(bg) : 0;
    WasmArray out = WasmArray::create<std::int32_t>(view.shape);
    std::size_t num = 0;
    if constexpr (sizeof(std::intptr_t) == sizeof(std::int32_t)) {
        num = slimcv::components_label_index_into(
            prep.data(), reinterpret_cast<std::intptr_t*>(out.mut_ptr<std::int32_t>()),
            view.shape, bg_val, conn);
    } else {
        std::vector<std::intptr_t> labeled(view.n);
        num = slimcv::components_label_index_into(
            prep.data(), labeled.data(), view.shape, bg_val, conn);
        auto* dst = out.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < view.n; ++i) dst[i] = static_cast<std::int32_t>(labeled[i]);
    }
    return {std::move(out), static_cast<double>(num)};
}

// ---------------------------------------------------------------------------
// regionprops & regionprops_table
// ---------------------------------------------------------------------------

template <typename T>
static void prepare_regionprops_2d_fast(const T* data, std::size_t rows, std::size_t cols,
                                        detail::RegionPropsState& out) {
    struct FastSlot {
        std::size_t min_r = 0;
        std::size_t max_r = 0;
        std::size_t min_c = 0;
        std::size_t max_c = 0;
        std::size_t pop = 0;
        bool active = false;
    };
    constexpr std::uint64_t kDenseLimit = 4096;
    thread_local std::vector<FastSlot> tls_dense(kDenseLimit);
    thread_local std::vector<std::uint32_t> tls_seen;
    tls_seen.clear();
    std::unordered_map<std::uint64_t, detail::RegionPropsBounds> extra;

    auto is_nonpos = [](T v) noexcept -> bool {
        if constexpr (std::is_signed_v<T>) return v <= 0;
        else return v == 0;
    };

#ifdef __wasm_simd128__
    const v128_t vzero32 = wasm_i32x4_splat(0);
#endif

    for (std::size_t r = 0; r < rows; ++r) {
        const T* const row = data + r * cols;
        std::size_t c = 0;
        while (c < cols) {
#ifdef __wasm_simd128__
            if constexpr (std::is_same_v<T, std::int32_t>) {
                while (c + 4 <= cols) {
                    const v128_t v = wasm_v128_load(row + c);
                    if (wasm_v128_any_true(wasm_i32x4_gt(v, vzero32))) break;
                    c += 4;
                }
            }
#endif
            while (c < cols && is_nonpos(row[c])) ++c;
            if (c >= cols) break;

            const T val = row[c];
            const std::size_t c0 = c++;
#ifdef __wasm_simd128__
            if constexpr (std::is_same_v<T, std::int32_t>) {
                if (c + 4 <= cols && row[c] == val) {
                    const v128_t vval = wasm_i32x4_splat(val);
                    while (c + 4 <= cols) {
                        const std::uint32_t eq = static_cast<std::uint32_t>(
                            wasm_i32x4_bitmask(wasm_i32x4_eq(wasm_v128_load(row + c), vval)));
                        if (eq != 0xFu) {
                            c += static_cast<std::size_t>(__builtin_ctz(~eq & 0xFu));
                            break;
                        }
                        c += 4;
                    }
                }
            }
#endif
            while (c < cols && row[c] == val) ++c;
            const std::size_t c1 = c;
            const std::size_t run_len = c1 - c0;
            const std::uint64_t lbl = static_cast<std::uint64_t>(val);
            if (lbl < kDenseLimit) {
                FastSlot& slot = tls_dense[static_cast<std::size_t>(lbl)];
                if (!slot.active) {
                    slot.min_r = r;
                    slot.max_r = r;
                    slot.min_c = c0;
                    slot.max_c = c1;
                    slot.pop = run_len;
                    slot.active = true;
                    tls_seen.push_back(static_cast<std::uint32_t>(lbl));
                } else {
                    slot.max_r = r;
                    if (c0 < slot.min_c) slot.min_c = c0;
                    if (c1 > slot.max_c) slot.max_c = c1;
                    slot.pop += run_len;
                }
            } else {
                auto it = extra.find(lbl);
                if (it == extra.end()) {
                    detail::RegionPropsBounds b;
                    b.label = lbl;
                    b.start = {r, c0, 0};
                    b.stop = {r + 1, c1, 0};
                    b.initial_population = run_len;
                    extra.emplace(lbl, b);
                } else {
                    auto& b = it->second;
                    b.stop[0] = r + 1;
                    if (c0 < b.start[1]) b.start[1] = c0;
                    if (c1 > b.stop[1]) b.stop[1] = c1;
                    b.initial_population += run_len;
                }
            }
        }
    }

    out.regions.clear();
    out.regions.reserve(tls_seen.size() + extra.size());
    for (const std::uint32_t id : tls_seen) {
        FastSlot& slot = tls_dense[id];
        detail::RegionPropsBounds b;
        b.label = id;
        b.start = {slot.min_r, slot.min_c, 0};
        b.stop = {slot.max_r + 1, slot.max_c, 0};
        b.initial_population = slot.pop;
        out.regions.push_back(b);
        slot.active = false;
    }
    for (const auto& kv : extra) {
        out.regions.push_back(kv.second);
    }
    if (out.regions.size() > 1) {
        std::sort(out.regions.begin(), out.regions.end(),
                  [](const auto& a, const auto& b) { return a.label < b.label; });
    }
}

std::shared_ptr<WasmRegionPropsState> regionprops_prepare_wasm(
    std::uintptr_t ptr, int dt, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument("Only 2-D and 3-D images supported.");
    }
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::Float32 ||
        view.dtype == WasmDType::Float64 || view.dtype == WasmDType::Complex64 ||
        view.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("Non-integer label_image types are ambiguous");
    }

    auto state = std::make_shared<WasmRegionPropsState>();
    const std::size_t item = dtype_size(view.dtype);
    const std::size_t nbytes = view.n * item;
    state->labels_storage.resize(nbytes);
    if (nbytes > 0) std::memcpy(state->labels_storage.data(), view.ptr, nbytes);

    ComponentsView cv;
    cv.data = state->labels_storage.data();
    cv.type = to_pixel_type(view.dtype);
    cv.shape = view.shape;
    cv.strides = slimcv::wasm::c_ptrdiff_byte_strides(view.shape, item);

    bool prepared = false;
    if (view.shape.size() == 2 && view.n > 0) {
        const std::size_t rows = view.shape[0];
        const std::size_t cols = view.shape[1];
        const std::size_t limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
        if (view.n <= limit / (2 * sizeof(std::intptr_t))) {
            state->state.labels = cv;
            state->state.workers = slimcv::get_num_threads();
            switch (view.dtype) {
                case WasmDType::Int32:
                    prepare_regionprops_2d_fast(
                        static_cast<const std::int32_t*>(cv.data), rows, cols, state->state);
                    prepared = true;
                    break;
                case WasmDType::UInt8:
                    prepare_regionprops_2d_fast(
                        static_cast<const std::uint8_t*>(cv.data), rows, cols, state->state);
                    prepared = true;
                    break;
                case WasmDType::Int8:
                    prepare_regionprops_2d_fast(
                        static_cast<const std::int8_t*>(cv.data), rows, cols, state->state);
                    prepared = true;
                    break;
                case WasmDType::Int16:
                    prepare_regionprops_2d_fast(
                        static_cast<const std::int16_t*>(cv.data), rows, cols, state->state);
                    prepared = true;
                    break;
                case WasmDType::UInt16:
                    prepare_regionprops_2d_fast(
                        static_cast<const std::uint16_t*>(cv.data), rows, cols, state->state);
                    prepared = true;
                    break;
                case WasmDType::UInt32:
                    prepare_regionprops_2d_fast(
                        static_cast<const std::uint32_t*>(cv.data), rows, cols, state->state);
                    prepared = true;
                    break;
                default:
                    break;
            }
        }
    }

    if (!prepared && !detail::prepare_regionprops_state(cv, state->state)) {
        // Fallback manual region discovery for any integer range/shape not accepted by fast path
        state->state.labels = cv;
        state->state.workers = slimcv::get_num_threads();
        const auto i64 = view_as_const<std::int64_t>(view);
        std::unordered_map<std::int64_t, std::size_t> idx_map;
        const std::size_t ndim = view.shape.size();
        const std::size_t d0 = ndim == 3 ? view.shape[0] : 1;
        const std::size_t h0 = ndim == 3 ? view.shape[1] : view.shape[0];
        const std::size_t w0 = ndim == 3 ? view.shape[2] : view.shape[1];
        for (std::size_t z = 0; z < d0; ++z) {
            for (std::size_t r = 0; r < h0; ++r) {
                for (std::size_t c = 0; c < w0; ++c) {
                    const std::int64_t lbl = i64[(z * h0 + r) * w0 + c];
                    if (lbl <= 0) continue;
                    auto it = idx_map.find(lbl);
                    if (it == idx_map.end()) {
                        const std::size_t idx = state->state.regions.size();
                        idx_map.emplace(lbl, idx);
                        detail::RegionPropsBounds b;
                        b.label = static_cast<std::uint64_t>(lbl);
                        if (ndim == 2) {
                            b.start = {r, c, 0};
                            b.stop = {r + 1, c + 1, 0};
                        } else {
                            b.start = {z, r, c};
                            b.stop = {z + 1, r + 1, c + 1};
                        }
                        b.initial_population = 1;
                        state->state.regions.push_back(b);
                    } else {
                        auto& b = state->state.regions[it->second];
                        if (ndim == 2) {
                            b.start[0] = std::min(b.start[0], r);
                            b.start[1] = std::min(b.start[1], c);
                            b.stop[0] = std::max(b.stop[0], r + 1);
                            b.stop[1] = std::max(b.stop[1], c + 1);
                        } else {
                            b.start[0] = std::min(b.start[0], z);
                            b.start[1] = std::min(b.start[1], r);
                            b.start[2] = std::min(b.start[2], c);
                            b.stop[0] = std::max(b.stop[0], z + 1);
                            b.stop[1] = std::max(b.stop[1], r + 1);
                            b.stop[2] = std::max(b.stop[2], c + 1);
                        }
                        ++b.initial_population;
                    }
                }
            }
        }
        std::sort(state->state.regions.begin(), state->state.regions.end(),
                  [](const auto& a, const auto& b) { return a.label < b.label; });
    }
    return state;
}

RegionTableResult regionprops_table_default_wasm(std::uintptr_t ptr, int dt, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dt, shape_js);
    if (view.shape.size() != 2 || view.dtype != WasmDType::Int32 ||
        view.shape[0] < 1 || view.shape[1] < 1 ||
        view.shape[0] > slimcv::regionprops_table_max_extent ||
        view.shape[1] > slimcv::regionprops_table_max_extent) {
        return {false, WasmArray::create<std::int32_t>({0}), WasmArray::create<std::int32_t>({0, 4})};
    }
    std::vector<RegionPropsTableRow> rows;
    if (!slimcv::regionprops_table_bounds(view.ptr, view.shape[0], view.shape[1], rows)) {
        return {false, WasmArray::create<std::int32_t>({0}), WasmArray::create<std::int32_t>({0, 4})};
    }
    WasmArray labels = WasmArray::create<std::int32_t>({rows.size()});
    WasmArray bboxes = WasmArray::create<std::int32_t>({rows.size(), 4});
    auto* ldst = labels.mut_ptr<std::int32_t>();
    auto* bdst = bboxes.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        ldst[i] = static_cast<std::int32_t>(rows[i].label);
        for (std::size_t k = 0; k < 4; ++k) {
            bdst[4 * i + k] = static_cast<std::int32_t>(rows[i].bbox[k]);
        }
    }
    return {true, std::move(labels), std::move(bboxes)};
}

} // namespace slimcv::wasm::measure

namespace slimcv::wasm::capi_detail {

std::size_t label_bool_2d_raw(const std::uint8_t* keys, std::int32_t* output,
                              std::size_t rows, std::size_t width,
                              std::uint8_t bg_val, bool diagonal) {
    return slimcv::wasm::measure::label_bool_2d_simd(keys, output, rows, width, bg_val, diagonal);
}

} // namespace slimcv::wasm::capi_detail

EMSCRIPTEN_BINDINGS(slimcv_measure) {
    using namespace emscripten;
    using namespace slimcv::wasm::measure;

    value_object<CircleFitResult>("measure_CircleFitResult")
        .field("ok", &CircleFitResult::ok)
        .field("cx", &CircleFitResult::cx)
        .field("cy", &CircleFitResult::cy)
        .field("radius", &CircleFitResult::radius);

    value_object<EllipseFitResult>("measure_EllipseFitResult")
        .field("ok", &EllipseFitResult::ok)
        .field("cx", &EllipseFitResult::cx)
        .field("cy", &EllipseFitResult::cy)
        .field("a", &EllipseFitResult::a)
        .field("b", &EllipseFitResult::b)
        .field("theta", &EllipseFitResult::theta);

    value_object<LineFitResult>("measure_LineFitResult")
        .field("ok", &LineFitResult::ok)
        .field("origin", &LineFitResult::origin)
        .field("direction", &LineFitResult::direction);

    value_object<LabelResult>("measure_LabelResult")
        .field("labels", &LabelResult::labels)
        .field("numLabels", &LabelResult::num_labels);

    value_object<PearsonResultBox>("measure_PearsonResult")
        .field("correlation", &PearsonResultBox::correlation)
        .field("pValue", &PearsonResultBox::p_value);

    value_object<MarchingCubesResult>("measure_MarchingCubesResult")
        .field("vertices", &MarchingCubesResult::vertices)
        .field("faces", &MarchingCubesResult::faces)
        .field("normals", &MarchingCubesResult::normals)
        .field("values", &MarchingCubesResult::values);

    value_object<RegionTableResult>("measure_RegionTableResult")
        .field("ok", &RegionTableResult::ok)
        .field("labels", &RegionTableResult::labels)
        .field("bboxes", &RegionTableResult::bboxes);

    class_<WasmRegionPropsState>("measure_RegionPropsState")
        .smart_ptr<std::shared_ptr<WasmRegionPropsState>>("measure_RegionPropsStatePtr")
        .function("regionCount", &WasmRegionPropsState::region_count)
        .function("regionMeta", &WasmRegionPropsState::region_meta)
        .function("regionLabel", &WasmRegionPropsState::region_label)
        .function("regionStart", &WasmRegionPropsState::region_start)
        .function("regionStop", &WasmRegionPropsState::region_stop)
        .function("regionMask", &WasmRegionPropsState::region_mask)
        .function("regionCoords", &WasmRegionPropsState::region_coords)
        .function("regionScaledCount", &WasmRegionPropsState::region_scaled_count)
        .function("regionExtent", &WasmRegionPropsState::region_extent);

    function("measure_fit_circle", &fit_circle_wasm);
    function("measure_circle_residuals", &circle_residuals_wasm);
    function("measure_predict_circle", &predict_circle_wasm);
    function("measure_fit_ellipse", &fit_ellipse_wasm);
    function("measure_ellipse_residuals", &ellipse_residuals_wasm);
    function("measure_predict_ellipse", &predict_ellipse_wasm);
    function("measure_line_model_nd_fit", &line_model_nd_fit_wasm);
    function("measure_line_model_nd_residuals", &line_model_nd_residuals_wasm);
    function("measure_line_model_nd_predict", &line_model_nd_predict_wasm);
    function("measure_ransac_trial_limit", &ransac_trial_limit_wasm);

    function("measure_approximate_polygon", &approximate_polygon_wasm);
    function("measure_subdivide_polygon", &subdivide_polygon_wasm);
    function("measure_points_in_poly", &points_in_poly_wasm);
    function("measure_grid_points_in_poly", &grid_points_in_poly_wasm);
    function("measure_block_reduce_sum", &block_reduce_sum_wasm);
    function("measure_rgb2gray", &rgb2gray_wasm);
    function("measure_blur_effect", &blur_effect_wasm);
    function("measure_moments_project", &moments_project_wasm);
    function("measure_moments_coords_reduce", &moments_coords_reduce_wasm);
    function("measure_inertia_tensor", &inertia_tensor_wasm);
    function("measure_inertia_eigvals", &inertia_eigvals_wasm);
    function("measure_moments_normalize_default", &moments_normalize_default_wasm);
    function("measure_moments_hu", &moments_hu_wasm);
    function("measure_euler_number", &euler_number_wasm);
    function("measure_perimeter", &perimeter_wasm);
    function("measure_perimeter_crofton", &perimeter_crofton_wasm);
    function("measure_shannon_entropy", &shannon_entropy_wasm);
    function("measure_find_contours", &find_contours_wasm);
    function("measure_intersection_coeff", &intersection_coeff_wasm);
    function("measure_manders_coloc_coeff", &manders_coloc_coeff_wasm);
    function("measure_manders_overlap_coeff", &manders_overlap_coeff_wasm);
    function("measure_pearson_corr_coeff", &pearson_corr_coeff_wasm);
    function("measure_marching_cubes", &marching_cubes_wasm);
    function("measure_mesh_surface_area", &mesh_surface_area_wasm);
    function("measure_profile_line", &profile_line_wasm);
    function("measure_label", &label_wasm);
    function("measure_regionprops_prepare", &regionprops_prepare_wasm);
    function("measure_regionprops_table_default", &regionprops_table_default_wasm);
}
