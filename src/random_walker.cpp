#include "slimcv/random_walker.hpp"
#include "slimcv/runtime.hpp"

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
    // Positive entries are seed classes. Zeros are unknown pixels.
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
            result.nodes.push_back(0);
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
    std::size_t depth, height, width, row, plane, storage, begin, end;

    explicit Grid(const std::vector<std::size_t>& shape)
        : depth(shape.size() == 3 ? shape[0] : 1),
          height(shape[shape.size() - 2]), width(shape.back()),
          row(width + 2), plane(row * (height + 2)),
          storage(plane * (depth > 1 ? depth + 2 : 1)),
          begin((depth > 1 ? plane : 0) + row + 1),
          end(begin + (depth - 1) * plane + (height - 1) * row + width) {}

    template<class Visit>
    bool visit_pixels(Visit visit) const {
        std::size_t i = 0;
        for (std::size_t z = 0; z < depth; ++z)
            for (std::size_t y = 0; y < height; ++y) {
                const auto start = begin + z * plane + y * row;
                for (std::size_t x = 0; x < width; ++x, ++i)
                    if (!visit(i, start + x, z, y, x)) return false;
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
    std::vector<double> w_x, w_y, w_z;
    std::vector<double> diag, inv_diag;
    std::vector<std::size_t> padded_unknown;
    std::vector<std::vector<SeedContribution>> rhs;

    Laplacian(Grid grid, std::size_t unknowns, std::size_t classes)
        : grid(grid), w_x(grid.storage), w_y(grid.storage),
          w_z(grid.depth > 1 ? grid.storage : 0), diag(grid.storage),
          inv_diag(grid.storage), padded_unknown(unknowns), rhs(classes) {}
};

struct StencilTerm {
    const double* weight;
    std::ptrdiff_t offset;
};

template<bool Volume>
auto stencil_terms(const Laplacian& laplacian) {
    const auto begin = laplacian.grid.begin;
    const auto row = static_cast<std::ptrdiff_t>(laplacian.grid.row);
    const StencilTerm up{laplacian.w_y.data() + (begin - row), -row};
    const StencilTerm left{laplacian.w_x.data() + (begin - 1), -1};
    const StencilTerm center{laplacian.diag.data() + begin, 0};
    const StencilTerm right{laplacian.w_x.data() + begin, 1};
    const StencilTerm down{laplacian.w_y.data() + begin, row};
    // Match the original CSR column order, from the lowest to highest index.
    if constexpr (Volume) {
        const auto plane = static_cast<std::ptrdiff_t>(laplacian.grid.plane);
        return std::array<StencilTerm, 7>{{
            {laplacian.w_z.data() + (begin - plane), -plane},
            up, left, center, right, down, {laplacian.w_z.data() + begin, plane}
        }};
    } else {
        return std::array<StencilTerm, 5>{up, left, center, right, down};
    }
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

template<class T>
double weight_scale(const T* data, std::size_t size, double beta) {
    using Float = std::conditional_t<std::is_same_v<T, float>, float, double>;
    const double mean = std::accumulate(data, data + size, 0.0) / size;
    const auto center = static_cast<Float>(mean);
    double variance = 0;
    bool varied = false;
    for (std::size_t i = 0; i < size; ++i) {
        const Float delta = data[i] - center;
        const Float square = delta * delta;
        variance += square;
        varied |= data[i] != data[0];
    }
    const auto deviation = std::sqrt(static_cast<Float>(variance / size));
    if (!varied || !(deviation > 0) || !std::isfinite(deviation))
        return std::numeric_limits<double>::quiet_NaN();
    return -static_cast<Float>(beta) / (Float{10} * deviation);
}

template<class T>
std::optional<Laplacian> build_laplacian(
    const T* data, const Markers& markers, const std::vector<std::size_t>& shape,
    const RandomWalkerOptions& options) {
    const auto pixels = markers.nodes.size();
    const auto unknowns = markers.unknown.size();
    const auto scale = weight_scale(data, pixels, options.beta);
    if (!std::isfinite(scale) || (scale == 0.0 && options.beta != 0.0))
        return std::nullopt;

    const Grid grid(shape);
    Laplacian laplacian(grid, unknowns, markers.count);
    const auto y_step = grid.width;
    const auto z_step = grid.width * grid.height;
    const auto w_x = options.spacing[shape.size() - 1];
    const auto w_y = options.spacing[shape.size() - 2];
    const auto w_z = options.spacing[0];
    std::size_t unknown = 0;
    if (!grid.visit_pixels([&](auto i, auto padded, auto z, auto y, auto x) {
        const auto set_edge = [&](double& coefficient, std::size_t step, double spacing) {
            const T diff = data[i + step] - data[i];
            const double gradient = diff / spacing;
            coefficient = -(std::exp(scale * (gradient * gradient)) + 1e-10);
            return std::isfinite(coefficient);
        };
        if ((x + 1 != grid.width && !set_edge(laplacian.w_x[padded], 1, w_x)) ||
            (y + 1 != grid.height && !set_edge(laplacian.w_y[padded], y_step, w_y)) ||
            (z + 1 != grid.depth && !set_edge(laplacian.w_z[padded], z_step, w_z)))
            return false;
        const bool seeded = markers.nodes[i] > 0;
        double diagonal = 0;
        const auto add = [&](int node, double coefficient) {
            diagonal -= coefficient;
            if (node > 0) {
                auto& entries = laplacian.rhs[node - 1];
                if (entries.empty() || entries.back().pixel != padded)
                    entries.push_back({padded, 0.0});
                entries.back().value -= coefficient;
            }
        };
        const auto add_back = [&](std::size_t step, double& coefficient) {
            const int node = markers.nodes[i - step];
            if (!seeded) add(node, coefficient);
            // Both endpoints have now seen this edge. Remove seed edges from
            // the stencil, retaining their diagonal and right-hand-side terms.
            if (seeded || node > 0) coefficient = 0;
        };
        if (z != 0) add_back(z_step, laplacian.w_z[padded - grid.plane]);
        if (y != 0) add_back(y_step, laplacian.w_y[padded - grid.row]);
        if (x != 0) add_back(1, laplacian.w_x[padded - 1]);
        if (!seeded) {
            if (x + 1 != grid.width) add(markers.nodes[i + 1], laplacian.w_x[padded]);
            if (y + 1 != grid.height) add(markers.nodes[i + y_step], laplacian.w_y[padded]);
            if (z + 1 != grid.depth) add(markers.nodes[i + z_step], laplacian.w_z[padded]);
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

template<bool Simd, std::size_t Terms>
bool solve_cg(
    const std::array<StencilTerm, Terms>& terms, const Laplacian& laplacian,
    ConjugateGradient& cg, Reductions sums, double tolerance) {
    const auto& grid = laplacian.grid;
    auto* const x = cg.solution.data() + grid.begin;
    auto* const r = cg.residual.data() + grid.begin;
    auto* const p = cg.direction.data() + grid.begin;
    auto* const ap = cg.product.data() + grid.begin;
    const auto* const inverse = laplacian.inv_diag.data() + grid.begin;
    const auto span = grid.end - grid.begin;
    const auto threshold = tolerance * std::sqrt(sums.norm_squared);
    double previous = 0;
    double alpha = 0;
    // Apply each solution update while the old direction is still in registers.
    // If the solve ends before a new direction is needed, apply the last update here.
    const auto finish_solution = [&] {
        for (std::size_t i = 0; i < span; ++i) x[i] += alpha * p[i];
    };
    for (std::size_t iteration = 0; iteration < 10 * laplacian.padded_unknown.size(); ++iteration) {
        const auto norm = std::sqrt(sums.norm_squared);
        if (norm < threshold || norm == 0) {
            if (iteration != 0) finish_solution();
            return true;
        }
        const auto beta = iteration == 0 ? 0.0 : sums.rho / previous;
        const auto curvature = apply_and_dot<Simd>(
            terms, x, p, ap, span, alpha, beta, iteration != 0, std::make_index_sequence<Terms>{});
        if (!(curvature > 0.0) || !std::isfinite(curvature)) return false;
        previous = sums.rho;
        alpha = previous / curvature;
        sums = update_residual<Simd>(r, ap, inverse, span, alpha);
    }
    finish_solution();
    return false;
}

template<bool Simd, bool Volume>
bool solve_classes(
    const Laplacian& laplacian, const Markers& markers, const RandomWalkerOptions& options,
    RandomWalkerResult& result, double* probabilities) {
    const auto size = markers.nodes.size();
    const auto unknowns = markers.unknown.size();
    const auto terms = stencil_terms<Volume>(laplacian);
    ConjugateGradient cg(laplacian.grid.storage);
    std::vector<double> best(options.return_probabilities ? 0 : unknowns);
    std::vector<int> seed_pixels;
    if (probabilities) {
        seed_pixels.reserve(size - unknowns);
        for (std::size_t pixel = 0; pixel < size; ++pixel)
            if (markers.nodes[pixel] > 0) seed_pixels.push_back(static_cast<int>(pixel));
    }
    for (std::size_t label = 0; label < markers.count; ++label) {
        if (label != 0) {
            std::fill(cg.solution.begin(), cg.solution.end(), 0.0);
            std::fill(cg.residual.begin(), cg.residual.end(), 0.0);
            std::fill(cg.direction.begin(), cg.direction.end(), 0.0);
        }
        Reductions sums;
        // Entries are in raster order. Omitted zero terms add +0 to both
        // ordered sums and leave the zero-initialized solver state untouched.
        for (const auto& [pixel, r] : laplacian.rhs[label]) {
            const auto z = laplacian.inv_diag[pixel] * r;
            cg.residual[pixel] = r;
            cg.direction[pixel] = z;
            sums.norm_squared += r * r;
            sums.rho += r * z;
        }
        if (!solve_cg<Simd>(terms, laplacian, cg, sums, options.tolerance))
            result.convergence_warning = true;
        auto* plane = probabilities ? probabilities + label * size : nullptr;
        for (std::size_t i = 0; i < unknowns; ++i) {
            const double probability = cg.solution[laplacian.padded_unknown[i]];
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
    if (laplacian.grid.depth > 1)
        return solve_classes<Simd, true>(laplacian, markers, options, result, probabilities);
    return solve_classes<Simd, false>(laplacian, markers, options, result, probabilities);
}

using AllocateProbabilities = double* (*)(void*, std::size_t);

std::optional<RandomWalkerResult> solve(
    const Laplacian& laplacian, const Markers& markers, const RandomWalkerOptions& options,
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
    if (!data || !markers || (shape.size() != 2 && shape.size() != 3) ||
        !std::isfinite(options.beta) || options.beta < 0 ||
        !std::isfinite(options.tolerance) || options.tolerance <= 0 ||
        !std::isfinite(options.probability_tolerance) || options.probability_tolerance < 0)
        return std::nullopt;
    // Pixel indices are int. This also bounds byte counts for the class-major
    // output and each padded plane, which has at most 27 entries per pixel.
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
            std::vector<double> normalized(pixels);
            std::transform(bytes, bytes + pixels, normalized.begin(),
                           [](std::uint8_t value) { return value * (1.0 / 255.0); });
            laplacian = build_laplacian(normalized.data(), *prepared, shape, options);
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
