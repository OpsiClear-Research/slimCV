#include "slimcv/random_walker.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>

#if defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#endif


#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

// Graph weights and output classes follow scikit-image 0.26's
// random_walker_segmentation.py (third_party/scikit-image-LICENSE.txt).
namespace slimcv {
namespace {

constexpr std::size_t max_classes = 32;

struct Markers {
    // Positive entries are seed classes; -k is the kth raster-ordered unknown (k >= 1).
    std::vector<int> nodes;
    std::vector<int> unknown;
    std::size_t count;
};

template<class T>
std::optional<Markers> prepare_markers(const void* input, std::size_t size) {
    const auto* values = static_cast<const T*>(input);
    std::array<T, max_classes> seeds;
    auto seed_end = seeds.begin();
    std::size_t unknowns = 0;
    for (std::size_t i = 0; i < size; ++i) {
        const T value = values[i];
        if constexpr (std::is_signed_v<T>) {
            if (value < 0) return std::nullopt;
        }
        if (!value) {
            ++unknowns;
        } else if (std::find(seeds.begin(), seed_end, value) == seed_end) {
            if (seed_end == seeds.end()) return std::nullopt;
            *seed_end++ = value;
        }
    }
    if (seed_end == seeds.begin() || unknowns == 0) return std::nullopt;
    std::sort(seeds.begin(), seed_end);

    Markers result{{}, {}, static_cast<std::size_t>(seed_end - seeds.begin())};
    result.nodes.reserve(size);
    result.unknown.reserve(unknowns);
    for (std::size_t i = 0; i < size; ++i) {
        const T value = values[i];
        if (!value) {
            result.nodes.push_back(-static_cast<int>(result.unknown.size() + 1));
            result.unknown.push_back(static_cast<int>(i));
        } else {
            const auto seed = std::lower_bound(seeds.begin(), seed_end, value);
            result.nodes.push_back(static_cast<int>(seed - seeds.begin()) + 1);
        }
    }
    return result;
}

std::optional<Markers> prepare_markers(const void* data, PixelType type, std::size_t count) {
    switch (type) {
        case PixelType::int8: return prepare_markers<std::int8_t>(data, count);
        case PixelType::uint8: return prepare_markers<std::uint8_t>(data, count);
        case PixelType::int16: return prepare_markers<std::int16_t>(data, count);
        case PixelType::uint16: return prepare_markers<std::uint16_t>(data, count);
        case PixelType::int32: return prepare_markers<std::int32_t>(data, count);
        case PixelType::uint32: return prepare_markers<std::uint32_t>(data, count);
        case PixelType::int64: return prepare_markers<std::int64_t>(data, count);
        case PixelType::uint64: return prepare_markers<std::uint64_t>(data, count);
        default: return std::nullopt;
    }
}

struct Grid {
    struct Axis {
        std::size_t length, step, padded_step;
        double spacing;
    };

    // Fastest axis first. Singleton axes have no edges or halo, but still
    // consume their original spacing entry and remain in the output shape.
    std::array<Axis, RandomWalkerOptions::max_rank> axes{};
    std::size_t rank = 0, storage = 1, begin = 0, end;

    Grid(const std::vector<std::size_t>& shape, const RandomWalkerOptions& options) {
        std::size_t step = 1;
        for (auto d = shape.size(); d-- > 0;) {
            if (shape[d] == 1) continue;
            axes[rank++] = {shape[d], step, storage, options.spacing[d]};
            step *= shape[d];
            begin += storage;
            storage *= shape[d] + 2;
        }
        end = storage - begin;
    }

    template<class Visit>
    bool visit_pixels(Visit visit) const {
        std::array<std::size_t, RandomWalkerOptions::max_rank> pos{};
        std::size_t i = 0;
        for (auto padded = begin; padded < end; ++padded) {
            if (!visit(i++, padded, pos)) return false;
            for (std::size_t a = 0; a < rank && ++pos[a] == axes[a].length; ++a) {
                pos[a] = 0;
                padded += 2 * axes[a].padded_step;  // Skip both sides of the halo.
            }
        }
        return true;
    }
};

struct Laplacian {
    struct SeedContribution {
        std::size_t pixel;
        double value;
    };

    Grid grid;
    // Off-diagonal coefficients indexed by the earlier endpoint of each edge.
    std::array<std::vector<double>, RandomWalkerOptions::max_rank> edges;
    std::vector<double> diag, inv_diag;
    std::vector<std::size_t> padded_unknown;
    std::vector<std::vector<SeedContribution>> rhs;
    // In compact rows, slot 0 of each solver vector is a permanent zero halo.
    std::vector<int> columns;
    std::vector<double> weights;

    Laplacian(const std::vector<std::size_t>& shape, const RandomWalkerOptions& options,
              std::size_t unknowns, std::size_t classes)
        : grid(shape, options), rhs(classes) {
        const bool sparse = unknowns <= (grid.end - grid.begin) / 2;
        const auto size = sparse ? unknowns + 1 : grid.storage;
        diag.resize(size);
        inv_diag.resize(size);
        if (sparse) {
            const auto slots = unknowns * 2 * grid.rank;
            columns.resize(slots);
            weights.resize(slots);
        } else {
            for (std::size_t a = 0; a < grid.rank; ++a) edges[a].resize(size);
            padded_unknown.resize(unknowns);
        }
    }

    bool compact() const { return !columns.empty(); }
    std::size_t unknown_index(std::size_t i) const { return compact() ? i + 1 : padded_unknown[i]; }

    void add_seed(int label, std::size_t pixel, double coefficient) {
        auto& entries = rhs[label - 1];
        if (entries.empty() || entries.back().pixel != pixel) entries.push_back({pixel, 0.0});
        entries.back().value -= coefficient;
    }
};

struct StencilTerm {
    const double* weight;
    std::ptrdiff_t offset;
};

template<std::size_t Axes>
auto stencil_terms(const Laplacian& laplacian) {
    const auto begin = laplacian.grid.begin;
    std::array<StencilTerm, 2 * Axes + 1> terms;
    terms[Axes] = {laplacian.diag.data() + begin, 0};
    // Match CSR column order, from the lowest to highest index.
    for (std::size_t a = 0; a < Axes; ++a) {
        const auto step = static_cast<std::ptrdiff_t>(laplacian.grid.axes[a].padded_step);
        const auto* edge = laplacian.edges[a].data() + begin;
        terms[Axes - 1 - a] = {edge - step, -step};
        terms[Axes + 1 + a] = {edge, step};
    }
    return terms;
}

#if defined(SLIMCV_AVX2) && (defined(__SSE2__) || defined(_M_X64))
#if defined(_MSC_VER) && !defined(__clang__)
#define SLIMCV_WALKER_AVX2 __declspec(noinline)
#else
#define SLIMCV_WALKER_AVX2 __attribute__((target("avx2"), noinline))
#endif

template<std::size_t Terms, std::size_t... I>
SLIMCV_WALKER_AVX2 double apply_stencil_tile(
    const std::array<StencilTerm, Terms>& terms,
    const std::array<const double*, Terms>& neighbors, double* solution, double* direction,
    double* product, std::size_t ready, std::size_t needed, double alpha, double beta,
    std::size_t begin, std::size_t end, double curvature,
    std::index_sequence<I...>) {
    const auto a = _mm256_set1_pd(alpha);
    const auto b = _mm256_set1_pd(beta);
    for (; ready + 4 <= needed; ready += 4) {
        const auto p = _mm256_loadu_pd(direction + ready);
        const auto z = _mm256_loadu_pd(product + ready);
        const auto x = _mm256_loadu_pd(solution + ready);
        _mm256_storeu_pd(solution + ready, _mm256_add_pd(x, _mm256_mul_pd(a, p)));
        _mm256_storeu_pd(direction + ready, _mm256_add_pd(z, _mm256_mul_pd(b, p)));
    }
    for (; ready < needed; ++ready) {
        solution[ready] += alpha * direction[ready];
        direction[ready] = product[ready] + beta * direction[ready];
    }

    // Copy the pointer arrays before storing products so their fields can stay
    // in registers throughout the stencil loop.
    const std::array weights{terms[I].weight...};
    const auto inputs = neighbors;
    for (auto i = begin; i < end; i += 4) {
        auto sum = _mm256_setzero_pd();
        ((sum = _mm256_add_pd(sum, _mm256_mul_pd(
              _mm256_loadu_pd(weights[I] + i), _mm256_loadu_pd(inputs[I] + i)))), ...);
        _mm256_storeu_pd(product + i, sum);
        const auto dots = _mm256_mul_pd(_mm256_loadu_pd(inputs[Terms / 2] + i), sum);
        const auto low = _mm256_castpd256_pd128(dots);
        const auto high = _mm256_extractf128_pd(dots, 1);
        // Keep the scalar summation order so convergence and class ties agree.
        curvature += _mm_cvtsd_f64(low);
        curvature += _mm_cvtsd_f64(_mm_unpackhi_pd(low, low));
        curvature += _mm_cvtsd_f64(high);
        curvature += _mm_cvtsd_f64(_mm_unpackhi_pd(high, high));
    }
    return curvature;
}
#endif

template<bool Simd, std::size_t Terms, std::size_t... I>
double apply_and_dot(
    const std::array<StencilTerm, Terms>& terms, double* solution, double* direction,
    double* product, std::size_t size, double alpha, double beta, bool update_direction,
    std::index_sequence<I...>) {
    const std::array<const double*, Terms> neighbors{(direction + terms[I].offset)...};
    const auto lookahead = static_cast<std::size_t>(terms.back().offset);
    double curvature = 0;
    std::size_t ready = 0;
    constexpr std::size_t tile = 256;
    for (std::size_t i = 0; i < size;) {
        const auto end = std::min(i + tile, size);
        // The stencil needs the new direction through its farthest neighbor.
        // Update those entries before overwriting any of their previous products.
        const auto needed = update_direction ? std::min(end + lookahead, size) : ready;
#if defined(SLIMCV_AVX2) && (defined(__SSE2__) || defined(_M_X64))
        if constexpr (Simd) {
            const auto vector_end = end - (end - i) % 4;
            if (vector_end != i) {
                curvature = apply_stencil_tile(
                    terms, neighbors, solution, direction, product, ready, needed, alpha, beta,
                    i, vector_end, curvature, std::index_sequence<I...>{});
                ready = needed;
                i = vector_end;
            }
        }
#endif
        for (; ready < needed; ++ready) {
            solution[ready] += alpha * direction[ready];
            direction[ready] = product[ready] + beta * direction[ready];
        }
        for (; i < end; ++i) {
            double sum = 0;
            ((sum += terms[I].weight[i] * neighbors[I][i]), ...);
            curvature += direction[i] * sum;
            product[i] = sum;
        }
    }
    return curvature;
}

template<std::size_t Sides>
double apply_compact_and_dot(const Laplacian& laplacian, double* x, double* p,
                             double* ap, std::size_t size, double alpha, double beta,
                             bool update_direction) {
    if (update_direction) {
        for (std::size_t i = 0; i < size; ++i) {
            x[i] += alpha * p[i];
            p[i] = ap[i] + beta * p[i];
        }
    }
    const double* direction = p - 1; // columns are one-based; missing terms read zero
    double curvature = 0;
    for (std::size_t i = 0; i < size; ++i) {
        const auto* col = laplacian.columns.data() + i * Sides;
        const auto* w = laplacian.weights.data() + i * Sides;
        double sum = 0;
        for (std::size_t j = 0; j < Sides / 2; ++j) sum += w[j] * direction[col[j]];
        sum += laplacian.diag[i + 1] * p[i];
        for (std::size_t j = Sides / 2; j < Sides; ++j) sum += w[j] * direction[col[j]];
        ap[i] = sum;
        curvature += p[i] * sum;
    }
    return curvature;
}

struct NormalizedBytes {
    const std::uint8_t* bytes;
    std::array<double, 256> values{};
    double sum = 0;

    NormalizedBytes(const std::uint8_t* data, std::size_t size) : bytes(data) {
        // Fuse conversion with the ordered mean pass. Keep only the byte
        // alphabet, not a double image, for variance and all edge endpoints.
        for (std::size_t i = 0; i < size; ++i) {
            const auto byte = bytes[i];
            const double value = byte * (1.0 / 255.0);
            values[byte] = value;
            sum += value;
        }
    }

    double operator[](std::size_t i) const { return values[bytes[i]]; }
};

template<class Samples>
double weight_scale(const Samples& data, std::size_t size, double beta) {
    using Float = std::remove_cvref_t<decltype(data[0])>;
    double sum;
    if constexpr (std::is_same_v<Samples, NormalizedBytes>) sum = data.sum;
    else sum = std::accumulate(data, data + size, 0.0);
    const auto center = static_cast<Float>(sum / size);
    const Float first = data[0];
    double variance = 0;
    bool varied = false;
    for (std::size_t i = 0; i < size; ++i) {
        const Float value = data[i];
        const Float delta = value - center;
        const Float square = delta * delta;
        variance += square;
        varied |= value != first;
    }
    const auto deviation = std::sqrt(static_cast<Float>(variance / size));
    if (!varied || !(deviation > 0) || !std::isfinite(deviation))
        return std::numeric_limits<double>::quiet_NaN();
    return -static_cast<Float>(beta) / (Float{10} * deviation);
}

template<class Samples>
std::optional<Laplacian> build_laplacian(
    const Samples& data, const Markers& markers, const std::vector<std::size_t>& shape,
    const RandomWalkerOptions& options) {
    const auto pixels = markers.nodes.size();
    const auto unknowns = markers.unknown.size();
    const auto scale = weight_scale(data, pixels, options.beta);
    if (!std::isfinite(scale) || (scale == 0.0 && options.beta != 0.0))
        return std::nullopt;

    Laplacian laplacian(shape, options, unknowns, markers.count);
    const auto& grid = laplacian.grid;
    const auto weight = [&](std::size_t i, const Grid::Axis& axis) {
        const auto diff = data[i + axis.step] - data[i];
        const double gradient = diff / axis.spacing;
        return -(std::exp(scale * (gradient * gradient)) + 1e-10);
    };
    if (laplacian.compact()) {
        const auto sides = 2 * grid.rank;
        const auto slot = [sides](int unknown) { return (static_cast<std::size_t>(-unknown) - 1) * sides; };
        if (!grid.visit_pixels([&](auto i, auto, const auto& pos) {
            const int node = markers.nodes[i];
            for (std::size_t a = 0; a < grid.rank; ++a) {
                const auto& axis = grid.axes[a];
                if (pos[a] + 1 == axis.length) continue;
                const double w = weight(i, axis);
                if (!std::isfinite(w)) return false;
                const int next = markers.nodes[i + axis.step];
                if (node < 0) {
                    const auto j = slot(node) + grid.rank + a;
                    laplacian.weights[j] = w;
                    laplacian.columns[j] = next;
                }
                if (next < 0) {
                    const auto j = slot(next) + grid.rank - 1 - a;
                    laplacian.weights[j] = w;
                    laplacian.columns[j] = node;
                }
            }
            if (node < 0) {
                const auto pixel = static_cast<std::size_t>(-node);
                const auto start = slot(node);
                double diagonal = 0;
                // Earlier endpoints already deposited the negative-axis terms.
                // Finalize only now, in the original diagonal and RHS order.
                for (auto j = start; j < start + sides; ++j) {
                    auto& col = laplacian.columns[j];
                    auto& w = laplacian.weights[j];
                    diagonal -= w;
                    if (col > 0) {
                        laplacian.add_seed(col, pixel, w);
                        w = 0;
                        col = 0;
                    } else {
                        col = -col;
                    }
                }
                laplacian.diag[pixel] = diagonal;
                laplacian.inv_diag[pixel] = 1.0 / diagonal;
            }
            return true;
        })) return std::nullopt;
        return laplacian;
    }
    std::size_t unknown = 0;
    if (!grid.visit_pixels([&](auto i, auto padded, const auto& pos) {
        const bool seeded = markers.nodes[i] > 0;
        double diagonal = 0;
        const auto add = [&](int node, double coefficient) {
            diagonal -= coefficient;
            if (node > 0) laplacian.add_seed(node, padded, coefficient);
        };
        for (auto a = grid.rank; a-- > 0;) {
            if (!pos[a]) continue;
            const auto& axis = grid.axes[a];
            auto& coefficient = laplacian.edges[a][padded - axis.padded_step];
            const int node = markers.nodes[i - axis.step];
            if (!seeded) add(node, coefficient);
            // Both endpoints have now seen this edge. Remove seed edges from
            // the stencil, retaining their diagonal and right-hand-side terms.
            if (seeded || node > 0) coefficient = 0;
        }
        for (std::size_t a = 0; a < grid.rank; ++a) {
            const auto& axis = grid.axes[a];
            if (pos[a] + 1 == axis.length) continue;
            const double w = weight(i, axis);
            if (!std::isfinite(w)) return false;
            laplacian.edges[a][padded] = w;
            if (!seeded) add(markers.nodes[i + axis.step], w);
        }
        if (!seeded) {
            laplacian.diag[padded] = diagonal;
            laplacian.inv_diag[padded] = 1.0 / diagonal;
            laplacian.padded_unknown[unknown++] = padded;
        }
        return true;
    })) return std::nullopt;
    return laplacian;
}

struct ConjugateGradient {
    std::vector<double> solution;
    std::vector<double> residual;
    std::vector<double> direction;
    std::vector<double> product;

    explicit ConjugateGradient(std::size_t size)
        : solution(size), residual(size), direction(size), product(size) {}
};

struct Reductions {
    double norm_squared = 0;
    double rho = 0;
};

#if defined(SLIMCV_AVX2) && (defined(__SSE2__) || defined(_M_X64))
SLIMCV_WALKER_AVX2 Reductions update_residual_vectors(
    double* r, double* ap, const double* inverse, std::size_t size, double alpha) {
    const auto a = _mm256_set1_pd(alpha);
    auto ordered_sums = _mm_setzero_pd();
    for (std::size_t i = 0; i < size; i += 4) {
        const auto update = _mm256_sub_pd(_mm256_loadu_pd(r + i),
                                          _mm256_mul_pd(a, _mm256_loadu_pd(ap + i)));
        const auto z = _mm256_mul_pd(_mm256_loadu_pd(inverse + i), update);
        _mm256_storeu_pd(r + i, update);
        _mm256_storeu_pd(ap + i, z);
        const auto squares = _mm256_mul_pd(update, update);
        const auto dots = _mm256_mul_pd(update, z);
        const auto square_lo = _mm256_castpd256_pd128(squares);
        const auto square_hi = _mm256_extractf128_pd(squares, 1);
        const auto dot_lo = _mm256_castpd256_pd128(dots);
        const auto dot_hi = _mm256_extractf128_pd(dots, 1);
        ordered_sums = _mm_add_pd(ordered_sums, _mm_unpacklo_pd(square_lo, dot_lo));
        ordered_sums = _mm_add_pd(ordered_sums, _mm_unpackhi_pd(square_lo, dot_lo));
        ordered_sums = _mm_add_pd(ordered_sums, _mm_unpacklo_pd(square_hi, dot_hi));
        ordered_sums = _mm_add_pd(ordered_sums, _mm_unpackhi_pd(square_hi, dot_hi));
    }
    return {_mm_cvtsd_f64(ordered_sums), _mm_cvtsd_f64(_mm_unpackhi_pd(ordered_sums, ordered_sums))};
}
#undef SLIMCV_WALKER_AVX2
#endif

template<bool Simd>
Reductions update_residual(
    double* r, double* ap, const double* inverse, std::size_t size, double alpha) {
    std::size_t i = 0;
    Reductions sums;
#if defined(SLIMCV_AVX2) && (defined(__SSE2__) || defined(_M_X64))
    if constexpr (Simd) {
        i = size - size % 4;
        sums = update_residual_vectors(r, ap, inverse, i, alpha);
    }
#endif
    for (; i < size; ++i) {
        const double update = r[i] - alpha * ap[i];
        const double z = inverse[i] * update;
        r[i] = update;
        ap[i] = z;  // Reuse the consumed stencil product for the next direction update.
        sums.norm_squared += update * update;
        sums.rho += update * z;
    }
    return sums;
}

template<bool Simd, class Apply>
bool solve_cg(const Apply& apply, const Laplacian& laplacian, ConjugateGradient& cg,
              std::size_t unknowns, Reductions sums, double tolerance) {
    const auto begin = laplacian.compact() ? 1 : laplacian.grid.begin;
    const auto span = laplacian.compact() ? unknowns : laplacian.grid.end - begin;
    auto* const x = cg.solution.data() + begin;
    auto* const r = cg.residual.data() + begin;
    auto* const p = cg.direction.data() + begin;
    auto* const ap = cg.product.data() + begin;
    const auto* const inverse = laplacian.inv_diag.data() + begin;
    const auto threshold = tolerance * std::sqrt(sums.norm_squared);
    double previous = 0;
    double alpha = 0;
    // Apply each solution update while the old direction is still in registers.
    // If the solve ends before a new direction is needed, apply the last update here.
    const auto finish_solution = [&] {
        for (std::size_t i = 0; i < span; ++i) x[i] += alpha * p[i];
    };
    for (std::size_t iteration = 0; iteration < 10 * unknowns; ++iteration) {
        const auto norm = std::sqrt(sums.norm_squared);
        if (norm < threshold || norm == 0) {
            if (iteration != 0) finish_solution();
            return true;
        }
        const auto beta = iteration == 0 ? 0.0 : sums.rho / previous;
        const auto curvature = apply(x, p, ap, span, alpha, beta, iteration != 0);
        if (!(curvature > 0.0) || !std::isfinite(curvature)) return false;
        previous = sums.rho;
        alpha = previous / curvature;
        sums = update_residual<Simd>(r, ap, inverse, span, alpha);
    }
    finish_solution();
    return false;
}

template<bool Simd, std::size_t Axes>
bool solve_classes(
    const Laplacian& laplacian, const Markers& markers, const RandomWalkerOptions& options,
    RandomWalkerResult& result, double* probabilities) {
    const auto size = markers.nodes.size();
    const auto unknowns = markers.unknown.size();
    constexpr std::size_t terms = 2 * Axes + 1;
    const auto dense = laplacian.compact() ? std::array<StencilTerm, terms>{} : stencil_terms<Axes>(laplacian);
    const auto apply = [&](double* x, double* p, double* ap, std::size_t span,
                           double alpha, double beta, bool update) {
        if (laplacian.compact())
            return apply_compact_and_dot<terms - 1>(laplacian, x, p, ap, span, alpha, beta, update);
        return apply_and_dot<Simd>(dense, x, p, ap, span, alpha, beta, update, std::make_index_sequence<terms>{});
    };
    const auto solve_label = [&](ConjugateGradient& cg, std::size_t label, bool reset) {
        if (reset) {
            std::fill(cg.solution.begin(), cg.solution.end(), 0.0);
            std::fill(cg.residual.begin(), cg.residual.end(), 0.0);
            std::fill(cg.direction.begin(), cg.direction.end(), 0.0);
        }
        Reductions sums;
        // RHS entries and all following reductions are in original raster order.
        for (const auto& [pixel, r] : laplacian.rhs[label]) {
            const auto z = laplacian.inv_diag[pixel] * r;
            cg.residual[pixel] = r;
            cg.direction[pixel] = z;
            sums.norm_squared += r * r;
            sums.rho += r * z;
        }
        return solve_cg<Simd>(apply, laplacian, cg, unknowns, sums, options.tolerance);
    };
    std::vector<int> seed_pixels;
    if (probabilities) {
        seed_pixels.reserve(size - unknowns);
        for (std::size_t pixel = 0; pixel < size; ++pixel)
            if (markers.nodes[pixel] > 0) seed_pixels.push_back(static_cast<int>(pixel));
    }

    const int workers = (markers.count > 1 && unknowns >= 1024)
        ? std::min<int>(get_num_threads(), static_cast<int>(markers.count)) : 1;
    if (workers > 1) {
        struct alignas(64) WorkerState {
            bool used = false;
            bool ok = true;
            bool convergence_warning = false;
            bool probability_warning = false;
            std::vector<double> best;
            std::vector<int> best_label;
        };
        std::vector<WorkerState> states(static_cast<std::size_t>(workers));
        detail::partition(markers.count, workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
            if (begin >= end) return;
            auto& st = states[id];
            st.used = true;
            ConjugateGradient cg(laplacian.inv_diag.size());
            if (!probabilities) {
                st.best.resize(unknowns);
                st.best_label.resize(unknowns);
            }
            for (std::size_t label = begin; label < end; ++label) {
                if (!solve_label(cg, label, label != begin))
                    st.convergence_warning = true;
                auto* plane = probabilities ? probabilities + label * size : nullptr;
                const bool first_in_worker = (label == begin);
                for (std::size_t i = 0; i < unknowns; ++i) {
                    const double probability = cg.solution[laplacian.unknown_index(i)];
                    if (!std::isfinite(probability)) {
                        st.ok = false;
                        return;
                    }
                    if (probability < -options.probability_tolerance ||
                        probability > 1.0 + options.probability_tolerance)
                        st.probability_warning = true;
                    if (plane) {
                        plane[markers.unknown[i]] = probability;
                    } else if (first_in_worker || probability > st.best[i]) {
                        st.best[i] = probability;
                        st.best_label[i] = static_cast<int>(label + 1);
                    }
                }
                if (plane)
                    for (const auto pixel : seed_pixels)
                        plane[pixel] = static_cast<double>(markers.nodes[pixel] == static_cast<int>(label + 1));
            }
        });
        std::vector<std::size_t> active;
        active.reserve(static_cast<std::size_t>(workers));
        for (std::size_t w = 0; w < states.size(); ++w) {
            if (!states[w].used) continue;
            if (!states[w].ok) return false;
            result.convergence_warning |= states[w].convergence_warning;
            result.probability_warning |= states[w].probability_warning;
            active.push_back(w);
        }
        if (!probabilities && !active.empty()) {
            const auto first_w = active[0];
            for (std::size_t i = 0; i < unknowns; ++i) {
                double best_val = states[first_w].best[i];
                int best_lbl = states[first_w].best_label[i];
                for (std::size_t k = 1; k < active.size(); ++k) {
                    const auto w = active[k];
                    if (states[w].best[i] > best_val) {
                        best_val = states[w].best[i];
                        best_lbl = states[w].best_label[i];
                    }
                }
                result.labels[markers.unknown[i]] = static_cast<std::int64_t>(best_lbl);
            }
        }
        return true;
    }

    ConjugateGradient cg(laplacian.inv_diag.size());
    std::vector<double> best(options.return_probabilities ? 0 : unknowns);
    for (std::size_t label = 0; label < markers.count; ++label) {
        if (!solve_label(cg, label, label != 0))
            result.convergence_warning = true;
        auto* plane = probabilities ? probabilities + label * size : nullptr;
        for (std::size_t i = 0; i < unknowns; ++i) {
            const double probability = cg.solution[laplacian.unknown_index(i)];
            if (!std::isfinite(probability)) return false;
            if (probability < -options.probability_tolerance ||
                probability > 1.0 + options.probability_tolerance)
                result.probability_warning = true;
            const auto pixel = markers.unknown[i];
            if (plane) {
                plane[pixel] = probability;
            } else if (label == 0 || probability > best[i]) {
                best[i] = probability;
                result.labels[pixel] = static_cast<std::int64_t>(label + 1);
            }
        }
        if (plane)
            for (const auto pixel : seed_pixels)
                plane[pixel] = static_cast<double>(markers.nodes[pixel] == static_cast<int>(label + 1));
    }
    return true;
}

template<bool Simd>
bool solve_grid(
    const Laplacian& laplacian, const Markers& markers, const RandomWalkerOptions& options,
    RandomWalkerResult& result, double* probabilities) {
    switch (laplacian.grid.rank) {
        case 1: return solve_classes<Simd, 1>(laplacian, markers, options, result, probabilities);
        case 2: return solve_classes<Simd, 2>(laplacian, markers, options, result, probabilities);
        case 3: return solve_classes<Simd, 3>(laplacian, markers, options, result, probabilities);
        case 4: return solve_classes<Simd, 4>(laplacian, markers, options, result, probabilities);
        default: return false;
    }
}

using AllocateProbabilities = double* (*)(void*, std::size_t);

std::optional<RandomWalkerResult> solve(
    const Laplacian& laplacian, Markers& markers, const RandomWalkerOptions& options,
    AllocateProbabilities allocate, void* context) {
    const auto size = markers.nodes.size();
    RandomWalkerResult result;
    result.classes = markers.count;
    double* probabilities = nullptr;
    if (options.return_probabilities) {
        if (allocate) {
            probabilities = allocate(context, markers.count);
        } else {
            result.probabilities.resize(size * markers.count);
            probabilities = result.probabilities.data();
        }
    } else {
        result.labels.assign(markers.nodes.begin(), markers.nodes.end());
        // Only probability planes need the seed map during the class solves.
        // Release it before allocating the per-worker CG vectors.
        std::vector<int>().swap(markers.nodes);
    }

    bool solved;
#if defined(SLIMCV_AVX2) && (defined(__SSE2__) || defined(_M_X64))
    if (has_avx2())
        solved = solve_grid<true>(laplacian, markers, options, result, probabilities);
    else
#endif
        solved = solve_grid<false>(laplacian, markers, options, result, probabilities);
    if (!solved) return std::nullopt;

    return result;
}

std::optional<RandomWalkerResult> random_walker_impl(
    const void* data, PixelType data_type, const void* markers, PixelType marker_type,
    const std::vector<std::size_t>& shape, const RandomWalkerOptions& options,
    AllocateProbabilities allocate, void* context) {
    if (!data || !markers || shape.empty() || shape.size() > options.spacing.size() ||
        !std::isfinite(options.beta) || options.beta < 0 ||
        !std::isfinite(options.tolerance) || options.tolerance <= 0 ||
        !std::isfinite(options.probability_tolerance) || options.probability_tolerance < 0)
        return std::nullopt;
    // Pixel indices are int. This also bounds byte counts for the class-major
    // output and each padded plane (at most 2^4 entries per pixel).
    constexpr auto max_pixels = std::min(
        std::size_t(std::numeric_limits<int>::max()) / 10,
        std::numeric_limits<std::size_t>::max() / (max_classes * sizeof(double)));
    std::size_t pixels = 1;
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        if (!shape[axis] || shape[axis] > max_pixels / pixels ||
            !std::isfinite(options.spacing[axis]) || options.spacing[axis] <= 0)
            return std::nullopt;
        pixels *= shape[axis];
    }
    auto prepared = prepare_markers(markers, marker_type, pixels);
    if (!prepared) return std::nullopt;
    std::optional<Laplacian> laplacian;
    switch (data_type) {
        case PixelType::float64:
            laplacian = build_laplacian(static_cast<const double*>(data), *prepared, shape, options);
            break;
        case PixelType::float32:
            laplacian = build_laplacian(static_cast<const float*>(data), *prepared, shape, options);
            break;
        case PixelType::uint8: {
            const auto* bytes = static_cast<const std::uint8_t*>(data);
            laplacian = build_laplacian(NormalizedBytes(bytes, pixels), *prepared, shape, options);
            break;
        }
        default:
            return std::nullopt;
    }
    if (!laplacian) return std::nullopt;
    return solve(*laplacian, *prepared, options, allocate, context);
}

}  // namespace

std::optional<RandomWalkerResult> random_walker(
    const void* data, PixelType data_type, const void* markers, PixelType marker_type,
    const std::vector<std::size_t>& shape, const RandomWalkerOptions& options) {
    return random_walker_impl(data, data_type, markers, marker_type, shape, options, nullptr, nullptr);
}

namespace detail {
std::optional<RandomWalkerResult> random_walker_with_output(
    const void* data, PixelType data_type, const void* markers, PixelType marker_type,
    const std::vector<std::size_t>& shape, const RandomWalkerOptions& options,
    double* (*allocate)(void*, std::size_t), void* context) {
    return random_walker_impl(data, data_type, markers, marker_type, shape, options, allocate, context);
}
}  // namespace detail

}  // namespace slimcv

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif
