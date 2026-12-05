#include "slimcv/components.hpp"
#include "slimcv/farid.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/graph_paths.hpp"
#include "slimcv/graph_rag.hpp"
#include "slimcv/hessian.hpp"
#include "slimcv/morphology.hpp"
#include "slimcv/rank.hpp"
#include "slimcv/restoration_denoise.hpp"
#include "slimcv/tv_chambolle.hpp"
#include "slimcv/watershed.hpp"

#include "../src/fft_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv {

// Internal native entry used by the binding for already-canonical Boolean keys.
std::size_t components_label_dense_bool(const std::uint8_t*, void*, bool,
    const std::vector<std::size_t>&, std::uint8_t, int);

} // namespace slimcv

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_morphology() {
    using namespace slimcv;
    using Image = std::array<std::uint8_t, 4>;
    using Op = MorphologyOp;
    const std::vector<std::size_t> shape{2, 2};
    const std::array<MorphologyFootprint, 3> footprints{{
        {{0, 0, 0, 1, 1, 0}},
        {{-1, 0, 0, 0, 0, 1}},
        {{0, -1, 0, 0}},
    }};
    const auto subset = [](const Image& a, const Image& b) {
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i] > b[i]) return false;
        }
        return true;
    };
    std::array<Image, 16> images{};
    for (std::size_t mask = 0; mask < images.size(); ++mask) {
        for (std::size_t i = 0; i < images[mask].size(); ++i) {
            images[mask][i] = static_cast<std::uint8_t>((mask >> i) & 1u);
        }
    }
    for (const auto& footprint : footprints) {
        const std::vector<MorphologyFootprint> plan{footprint};
        const auto apply = [&](const Image& image, Op op) {
            Image out{};
            morphology_into(image.data(), out.data(), PixelType::uint8, PixelType::uint8,
                            shape, plan, op, MorphologyMode::ignore);
            return out;
        };
        // Binary erosion samples x + b and dilation samples x - b for the same footprint.
        std::array<Image, 16> eroded{}, dilated{};
        for (std::size_t i = 0; i < images.size(); ++i) {
            eroded[i] = apply(images[i], Op::binary_erosion);
            dilated[i] = apply(images[i], Op::binary_dilation);
        }
        for (std::size_t i = 0; i < images.size(); ++i) {
            for (std::size_t j = 0; j < images.size(); ++j) {
                require(subset(dilated[i], images[j]) == subset(images[i], eroded[j]),
                        "binary morphology Galois adjunction failed");
            }
            const auto opened = apply(images[i], Op::binary_opening);
            const auto closed = apply(images[i], Op::binary_closing);
            require(opened == apply(eroded[i], Op::binary_dilation) &&
                    closed == apply(dilated[i], Op::binary_erosion),
                    "binary opening or closing differs from its adjoint composition");
            require(subset(opened, images[i]) && subset(images[i], closed),
                    "binary opening or closing violated its pointwise bound");
            require(apply(opened, Op::binary_opening) == opened &&
                    apply(closed, Op::binary_closing) == closed,
                    "binary opening or closing is not idempotent");
        }
    }
}

void check_shortest_paths() {
    namespace paths = slimcv::graph_paths;
    using paths::Index;
    using Costs = std::array<double, 4>;
    const paths::Grid grid({2, 2}, {{1, 0}, {0, 1}, {0, -1}, {-1, 0}}, {1, 2, 2, 1});
    const paths::Grid reversed({2, 2}, {{-1, 0}, {0, -1}, {0, 1}, {1, 0}}, {1, 2, 2, 1});
    constexpr Costs alphabet{0.0, 1.0, 2.0, -1.0};
    const auto neighbors = [](Index from, Index to) {
        // A Fortran-order index on this grid stores one bit per coordinate.
        const auto changed = from ^ to;
        return changed == 1 || changed == 2;
    };
    for (const auto mode : {paths::Cost::destination, paths::Cost::geometric}) {
        const paths::Search search{mode};
        const bool geometric = mode == paths::Cost::geometric;
        Costs distance{};
        std::array<paths::Offset, 4> predecessor{};
        for (unsigned code = 0; code < 256; ++code) {
            Costs costs{};
            for (std::size_t i = 0; i < costs.size(); ++i) {
                costs[i] = alphabet[(code >> (2 * i)) & 3u];
            }
            const auto step_cost = [&](Index from, Index to) {
                const double length = (from ^ to) == 1 ? 1.0 : 2.0;
                return geometric ? length * (costs[from] + costs[to]) / 2.0 : costs[to];
            };
            const double initial = geometric ? 0.0 : costs[0];
            Costs minimum;
            minimum.fill(std::numeric_limits<double>::infinity());
            const auto enumerate = [&](auto&& visit, Index node, unsigned seen, double total) -> void {
                minimum[node] = std::min(minimum[node], total);
                for (Index next = 0; next < 4; ++next) {
                    if (neighbors(node, next) && costs[next] >= 0 && !(seen & (1u << next))) {
                        visit(visit, next, seen | (1u << next), total + step_cost(node, next));
                    }
                }
            };
            // The active graph has no source when node 0 is blocked. A supplied seed
            // would be initialized by find_costs even if its weight were negative.
            paths::Shape starts;
            if (costs[0] >= 0) {
                starts.push_back(0);
                enumerate(enumerate, 0, 1u, initial);
            }
            paths::find_costs(grid, costs.data(), starts, {}, search,
                              distance.data(), predecessor.data());
            require(distance == minimum, "shortest-path costs differ from the simple-path minimum");
            for (Index node = 0; node < 4; ++node) {
                if (costs[node] < 0) continue;
                for (Index next = 0; next < 4; ++next) {
                    if (neighbors(node, next) && costs[next] >= 0) {
                        require(distance[next] <= distance[node] + step_cost(node, next),
                                "shortest-path Bellman inequality failed");
                    }
                }
                if (!std::isfinite(distance[node])) continue;
                const auto path = paths::traceback(grid, distance.data(), predecessor.data(), node);
                require(!path.empty() && path.front() == 0 && path.back() == node &&
                        predecessor[0] == -1, "shortest-path traceback has invalid endpoints");
                for (std::size_t i = 1; i < path.size(); ++i) {
                    const auto from = path[i - 1], to = path[i];
                    const auto move = static_cast<std::size_t>(predecessor[to]);
                    require(neighbors(from, to) && costs[from] >= 0 && costs[to] >= 0 &&
                            move < grid.offsets().size() &&
                            grid.offsets()[move][0] == to % 2 - from % 2 &&
                            grid.offsets()[move][1] == to / 2 - from / 2,
                            "shortest-path predecessor is not a legal grid step");
                    require(distance[to] == distance[from] + step_cost(from, to),
                            "shortest-path predecessor relaxation is not tight");
                }
            }
        }
        const Costs zeros{};
        paths::find_costs(grid, zeros.data(), {0}, {}, search, distance.data(), predecessor.data());
        require(paths::traceback(grid, distance.data(), predecessor.data(), 3) == paths::Shape{0, 1, 3},
                "shortest-path tie did not select the first explicit offset");
        paths::find_costs(reversed, zeros.data(), {0}, {}, search, distance.data(), predecessor.data());
        require(paths::traceback(reversed, distance.data(), predecessor.data(), 3) == paths::Shape{0, 2, 3},
                "reversing explicit offsets did not flip the shortest-path tie");
    }
}

void check_rag() {
    namespace rag = slimcv::graph_rag;
    const std::int32_t csr_offsets[]{0, 6, 7, 7};
    const std::int32_t csr_columns[]{1, 1, 1, 1, 2, 2, 2};
    std::array<double, 7> samples{1, 3, 5, 7, 2, 4, 9};
    // Columns must stay sorted. Permute samples within each duplicate edge run.
    do {
        do {
            const auto edges = rag::collapse_boundary_csr(std::span<const std::int32_t>{csr_offsets},
                std::span<const std::int32_t>{csr_columns}, std::span<const double>{samples});
            require(edges.size() == 3, "RAG boundary collapse returned the wrong number of edges");
            require(edges[0].edge.first == 0 && edges[0].edge.second == 1 &&
                    edges[0].count == 4 && edges[0].total == 4.0 &&
                    edges[1].edge.first == 0 && edges[1].edge.second == 2 &&
                    edges[1].count == 2 && edges[1].total == 3.0 &&
                    edges[2].edge.first == 1 && edges[2].edge.second == 2 &&
                    edges[2].count == 1 && edges[2].total == 9.0,
                    "RAG boundary collapse changed the sample bag counts or means");
        } while (std::next_permutation(samples.begin() + 4, samples.begin() + 6));
    } while (std::next_permutation(samples.begin(), samples.begin() + 4));

    const std::int32_t csc_offsets[]{0, 3, 5, 8};
    const std::int32_t csc_rows[]{0, 1, 2, 0, 1, 0, 1, 2};
    const double csc_values[]{2, 3, 5, 7, 11, 13, 17, 19};
    const std::int32_t order[]{2, 0};
    std::vector<std::int32_t> offsets, rows;
    std::vector<double> values;
    require(rag::extract_induced_csc(csc_offsets, csc_rows, csc_values, order, offsets, rows, values),
            "RAG induced CSC did not report its nonzero off-diagonal entries");
    require(offsets == std::vector<std::int32_t>{0, 2, 4} &&
            rows == std::vector<std::int32_t>{0, 1, 0, 1} &&
            values == std::vector<double>{19, 5, 13, 2},
            "RAG induced CSC is not the transposed restriction in the requested node order");

    const std::int32_t path_offsets[]{0, 2, 5, 7};
    const std::int32_t path_rows[]{0, 1, 0, 1, 2, 1, 2};
    const double weights[]{1, 1, 1, 1, 1, 1, 1};
    const double degrees[]{2, 3, 2};
    const double off_diagonal = -1.0 / std::sqrt(6.0);
    // L_sym = I - D^(-1/2) W D^(-1/2) on the unit-loop path.
    const double laplacian[]{0.5, off_diagonal, off_diagonal, 2.0 / 3.0,
                             off_diagonal, off_diagonal, 0.5};
    const double initial[]{2, 1, 0};
    std::array<double, 3> vector{}, applied{};
    require(rag::fiedler_vector(vector.size(), path_offsets, path_rows, laplacian,
                               path_offsets, path_rows, weights, degrees, initial, 2, vector.data()),
            "RAG Fiedler solver rejected the unit-loop path");
    const double signed_magnitude = std::copysign(1.0 / std::sqrt(2.0), vector[0]);
    const std::array<double, 3> expected{signed_magnitude, 0.0, -signed_magnitude};
    constexpr double tolerance = 1e-12;
    double orthogonality = 0.0;
    for (std::size_t col = 0; col < vector.size(); ++col) {
        require(std::abs(vector[col] - expected[col]) < tolerance,
                "RAG Fiedler vector differs from the analytical direction");
        orthogonality += std::sqrt(degrees[col]) * vector[col];
        for (auto k = path_offsets[col]; k < path_offsets[col + 1]; ++k) {
            applied[path_rows[k]] += laplacian[k] * vector[col];
        }
    }
    for (std::size_t i = 0; i < vector.size(); ++i) {
        require(std::abs(applied[i] - 0.5 * vector[i]) < tolerance,
                "RAG Fiedler eigenvalue or residual differs from the analytical pair");
    }
    const double norm_squared = std::inner_product(vector.begin(), vector.end(), vector.begin(), 0.0);
    require(std::abs(norm_squared - 1.0) < tolerance, "RAG Fiedler vector is not normalized");
    require(std::abs(orthogonality) < tolerance, "RAG Fiedler vector is not orthogonal to sqrt(degree)");
}

void check_tv_adjoint() {
    using namespace slimcv;
    constexpr std::size_t height = 2, width = 3, pixels = height * width;
    constexpr auto type = TvScalarType::float64;
    const std::vector<std::size_t> shape{height, width};
    const std::vector<std::ptrdiff_t> strides{width * sizeof(double), sizeof(double)};
    using Dual = std::array<double, 2 * pixels>;
    std::array<Dual, pixels> gradients{};
    for (std::size_t i = 0; i < pixels; ++i) {
        std::array<double, pixels> basis{};
        basis[i] = 1.0;
        tv_chambolle_gradient_into({basis.data(), type, shape, strides},
                                   {gradients[i].data(), type, shape});
    }
    // The forward difference vanishes on the terminal slice of each axis.
    // Use the dual space of in-bounds edges (zero flux on those slices).
    for (std::size_t edge = 0; edge < 2 * pixels; ++edge) {
        const bool vertical = edge < pixels;
        const std::size_t tail = edge % pixels, head = tail + (vertical ? width : 1);
        if ((vertical && head >= pixels) || (!vertical && head % width == 0)) {
            for (const auto& gradient : gradients) {
                require(gradient[edge] == 0.0, "TV forward difference is nonzero at a terminal slice");
            }
            continue;
        }
        Dual basis{};
        basis[edge] = 1.0;
        std::array<double, pixels> divergence{};
        tv_chambolle_divergence_into({basis.data(), type, shape},
                                     {divergence.data(), type, shape, strides});
        for (std::size_t i = 0; i < pixels; ++i) {
            const double coefficient = static_cast<double>(i == head) - static_cast<double>(i == tail);
            require(gradients[i][edge] == coefficient, "TV forward difference has the wrong edge coefficient");
            require(gradients[i][edge] == divergence[i], "TV gradient and divergence are not adjoints");
        }
    }
}

int border_coordinate(int index, int length, slimcv::GaussianBorder mode) {
    using Border = slimcv::GaussianBorder;
    if (index >= 0 && index < length) return index;
    if (mode == Border::constant) return -1;
    if (mode == Border::nearest || length == 1) return std::clamp(index, 0, length - 1);
    if (mode == Border::wrap) return (index % length + length) % length;
    // Reflect repeats the endpoint, while mirror reflects around its center.
    const int repeat = mode == Border::reflect ? 1 : 0;
    while (index < 0 || index >= length) {
        index = index < 0 ? -index - repeat : 2 * (length - 1) - index + repeat;
    }
    return index;
}

template<class T>
double dense_stencil(std::span<const T> image, int rows, int cols, int y, int x,
                     std::span<const double> vertical, std::span<const double> horizontal,
                     slimcv::GaussianBorder mode) {
    double result = 0;
    for (int j = 0; j < static_cast<int>(vertical.size()); ++j) {
        const int sy = border_coordinate(y + static_cast<int>(vertical.size() / 2) - j, rows, mode);
        if (sy < 0) continue;
        for (int i = 0; i < static_cast<int>(horizontal.size()); ++i) {
            const int sx = border_coordinate(x + static_cast<int>(horizontal.size() / 2) - i, cols, mode);
            if (sx >= 0) result += (vertical[j] * horizontal[i]) * image[sy * cols + sx];
        }
    }
    return result;
}

void check_stencil_laws() {
    using namespace slimcv;
    using Border = GaussianBorder;
    constexpr std::array modes{Border::reflect, Border::constant, Border::nearest,
                               Border::mirror, Border::wrap};
    constexpr std::array farid_modes{FaridBorder::reflect, FaridBorder::constant,
        FaridBorder::nearest, FaridBorder::mirror, FaridBorder::wrap};
    constexpr std::array<double, 3> u{.25, .5, .25};
    constexpr std::array<double, 5> v{.0625, .25, .375, .25, .0625};
    constexpr std::array<double, 5> smooth{
        .0376593171958126, .249153396177344, .426374573253687, .249153396177344, .0376593171958126};
    constexpr std::array<double, 5> edge{
        .109603762960254, .276690988455557, 0, -.276690988455557, -.109603762960254};
    const double gain = std::accumulate(smooth.begin(), smooth.end(), 0.0) * 2 * (edge[0] + edge[1]);

    const auto check = [&]<class T>(PixelType type) {
        constexpr std::array shapes{std::array{3, 5}, std::array{1, 5}, std::array{3, 1},
                                    std::array{1, 2}, std::array{1, 1}};
        for (const auto [rows, cols] : shapes) {
            const std::vector<std::size_t> shape{std::size_t(rows), std::size_t(cols)};
            std::vector<T> image(rows * cols), actual(image.size());
            image.front() += T(1.25);
            image[cols / 2] -= T(.5);
            image.back() += T(2);
            for (const auto mode : modes) {
                const std::vector<GaussianPass> passes{
                    {1, {v.begin(), v.end()}, mode, 0}, {0, {u.begin(), u.end()}, mode, 0}};
                gaussian_nd_into(image.data(), actual.data(), type, type, shape, passes, true);
                for (int y = 0; y < rows; ++y)
                    for (int x = 0; x < cols; ++x)
                        require(actual[y * cols + x] == dense_stencil<T>(image, rows, cols, y, x, u, v, mode),
                                "Gaussian separable passes differ from the dense dyadic stencil");
            }
        }

        constexpr int rows = 5, cols = 11;
        using Image = std::array<T, rows * cols>;
        const std::vector<std::size_t> shape{rows, cols};
        Image image{};
        image[0] = T(1);
        image[1 * cols + 4] = T(-2);
        image[3 * cols + 8] = T(.75);
        image.back() = T(.5);
        const auto flipped_index = [](int axis, int i) {
            const int y = i / cols, x = i % cols;
            return axis == 0 ? (rows - 1 - y) * cols + x : y * cols + cols - 1 - x;
        };
        const double tolerance = 32 * std::numeric_limits<T>::epsilon() * 2 * gain;
        for (std::size_t border = 0; border < modes.size(); ++border) {
            const auto mode = modes[border];
            const std::vector<std::vector<HessianPass>> plans{
                {{{0, {-.5, 0, .5}, mode, 0}, true}},
                {{{1, {-.5, 0, .5}, mode, 0}, true}}};
            const auto hessian = [&](const Image& input) {
                std::array<Image, 3> fields{};
                void* outputs[]{fields[0].data(), fields[1].data(), fields[2].data()};
                require(hessian_matrix_into(input.data(), type, outputs, shape, plans, true),
                        "Hessian rejected the directional derivative fixture");
                return fields;
            };
            const auto fields = hessian(image);
            std::array<Image, 2> directions{};
            for (int axis = 0; axis < 2; ++axis) {
                farid_into(image.data(), directions[axis].data(), type, shape, {axis},
                           farid_modes[border], 0, true);
                for (int i = 0; i < rows * cols; ++i) {
                    const double expected = dense_stencil<T>(image, rows, cols, i / cols, i % cols,
                        axis == 0 ? edge : smooth, axis == 1 ? edge : smooth, mode);
                    require(std::abs(directions[axis][i] - expected) <= tolerance,
                            "directional Farid differs from the oriented dense outer product");
                }
            }

            for (int axis = 0; axis < 2; ++axis) {
                Image flipped{}, response{};
                for (int i = 0; i < rows * cols; ++i) flipped[i] = image[flipped_index(axis, i)];
                const auto reflected = hessian(flipped);
                constexpr int orders[3][2]{{2, 0}, {1, 1}, {0, 2}};
                for (int field = 0; field < 3; ++field) {
                    const int sign = orders[field][axis] % 2 ? -1 : 1;
                    for (int i = 0; i < rows * cols; ++i)
                        require(reflected[field][i] == sign * fields[field][flipped_index(axis, i)],
                                "Hessian reflection has incorrect derivative parity");
                }
                for (int direction = 0; direction < 2; ++direction) {
                    farid_into(flipped.data(), response.data(), type, shape, {direction},
                               farid_modes[border], 0, true);
                    const int sign = direction == axis ? -1 : 1;
                    for (int i = 0; i < rows * cols; ++i)
                        require(std::abs(response[i] - sign * directions[direction][flipped_index(axis, i)])
                                    <= tolerance, "directional Farid reflection has incorrect parity");
                }
            }
        }
    };
    check.template operator()<float>(PixelType::float32);
    check.template operator()<double>(PixelType::float64);
}

void check_rank_median_laws() {
    using namespace slimcv;
    using Window = std::array<std::uint8_t, 9>;
    constexpr int binary_count = 512, permutation_count = 630;
    constexpr int tiles_per_row = 32, cols = 3 * tiles_per_row + 2;
    constexpr int rows = 3 * ((binary_count + permutation_count + tiles_per_row - 1) / tiles_per_row);
    std::vector<std::uint8_t> image(rows * cols), medians(image.size());
    const auto top_left = [](int tile) {
        return 3 * (tile / tiles_per_row) * cols + 3 * (tile % tiles_per_row);
    };
    const auto put = [&](int tile, const Window& window) {
        for (int bit = 0; bit < 9; ++bit) image[top_left(tile) + bit / 3 * cols + bit % 3] = window[bit];
    };
    const auto median = [&](int tile) { return medians[top_left(tile) + cols + 1]; };
    for (unsigned code = 0; code < binary_count; ++code) {
        Window window{};
        for (int bit = 0; bit < 9; ++bit) window[bit] = (code >> bit) & 1u;
        put(code, window);
    }
    Window window{0, 0, 0, 0, 17, 255, 255, 255, 255};
    int tile = binary_count;
    do {
        put(tile++, window);
    } while (std::next_permutation(window.begin(), window.end()));
    require(tile == binary_count + permutation_count, "incorrect number of ternary median fixtures");

    const Window footprint{1, 1, 1, 1, 1, 1, 1, 1, 1};
    RankView view;
    view.image = image.data();
    view.footprint = footprint.data();
    view.output = medians.data();
    view.shape = {1, rows, cols};
    view.footprint_shape = {1, 3, 3};
    view.center = {0, 1, 1};
    view.output_strides = {rows * cols, cols, 1};
    // The two extra columns put every tile center in a full 32-column SIMD block.
    rank_filter_into(view, RankOperation::median);
    int increases = 0;
    for (unsigned code = 0; code < binary_count; ++code) {
        require(median(code) == (std::popcount(code) >= 5), "binary rank median differs from majority");
        for (unsigned bit = 1; bit < binary_count; bit <<= 1) {
            if (code & bit) continue;
            ++increases;
            require(median(code) <= median(code | bit), "rank median decreased after raising a sample");
        }
    }
    require(increases == 2304, "incorrect number of single-bit median increases");
    for (int i = binary_count; i < tile; ++i)
        require(median(i) == 17, "rank median changed under a sample permutation");

    // Use distinct border samples so corner windows distinguish upper and lower medians.
    const std::array<std::uint8_t, 12> border{9, 1, 8, 2, 4, 6, 3, 7, 11, 0, 10, 5};
    std::array<std::uint8_t, border.size()> cropped{};
    view.image = border.data();
    view.output = cropped.data();
    view.shape = {1, 3, 4};
    view.output_strides = {12, 4, 1};
    rank_filter_into(view, RankOperation::median);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 4; ++x) {
            if (y == 1 && x > 0 && x < 3) continue;
            Window samples{};
            int count = 0;
            for (int j = std::max(0, y - 1); j <= std::min(2, y + 1); ++j)
                for (int i = std::max(0, x - 1); i <= std::min(3, x + 1); ++i)
                    samples[count++] = border[j * 4 + i];
            std::sort(samples.begin(), samples.begin() + count);
            require(cropped[y * 4 + x] == samples[count / 2], "cropped rank window has the wrong upper median");
        }
    }
}

void check_component_laws() {
    using namespace slimcv;
    const auto check = []<std::size_t N>(const std::array<std::intptr_t, N>& keys, int cols,
                                        std::uint8_t background, bool binary) {
        const std::vector<std::size_t> shape{N / cols, std::size_t(cols)};
        std::array<std::intptr_t, N> four{}, eight{};
        for (int connectivity : {1, 2}) {
            std::array<int, N> expected{};
            int components = 0;
            for (int seed = 0; seed < static_cast<int>(N); ++seed) {
                if (keys[seed] == background || expected[seed] != 0) continue;
                std::array<int, N> queue{};
                queue[0] = seed;
                expected[seed] = ++components;
                for (int head = 0, tail = 1; head < tail; ++head) {
                    const int from = queue[head];
                    for (int to = 0; to < static_cast<int>(N); ++to) {
                        if (expected[to] != 0 || keys[to] != keys[seed]) continue;
                        const int dy = std::abs(from / cols - to / cols);
                        const int dx = std::abs(from % cols - to % cols);
                        if (connectivity == 1 ? dy + dx == 1 : std::max(dy, dx) == 1) {
                            expected[to] = components;
                            queue[tail++] = to;
                        }
                    }
                }
            }

            const auto verify = [&](const auto& labels, std::size_t count) {
                require(count == std::size_t(components), "component count differs from BFS");
                std::array<unsigned, N> related{};
                for (std::size_t i = 0; i < N; ++i) {
                    require((labels[i] == 0) == (keys[i] == background), "component background differs");
                    require(labels[i] == expected[i], "component partition or C-order numbering differs from BFS");
                    if (keys[i] == background) continue;
                    for (std::size_t j = 0; j < N; ++j)
                        if (labels[i] == labels[j]) related[i] |= 1u << j;
                    require(related[i] & (1u << i), "component relation is not reflexive");
                }
                for (std::size_t i = 0; i < N; ++i) {
                    for (std::size_t j = i + 1; j < N; ++j) {
                        const bool same = (related[i] & (1u << j)) != 0;
                        require(same == ((related[j] & (1u << i)) != 0), "component relation is not symmetric");
                        if (same) require(related[i] == related[j], "component relation is not transitive");
                    }
                }
            };

            auto& index_labels = connectivity == 1 ? four : eight;
            index_labels.fill(-1);
            verify(index_labels, components_label_index_into(keys.data(), index_labels.data(), shape,
                                                             background, connectivity));
            if (binary) {
                std::array<std::uint8_t, N> bytes{};
                std::copy(keys.begin(), keys.end(), bytes.begin());
                std::array<std::int32_t, N> narrow{};
                std::array<std::intptr_t, N> wide{};
                for (const auto label : {components_label_bool_into, components_label_dense_bool}) {
                    narrow.fill(-1);
                    wide.fill(-1);
                    verify(narrow, label(bytes.data(), narrow.data(), false, shape, background, connectivity));
                    verify(wide, label(bytes.data(), wide.data(), true, shape, background, connectivity));
                }
            }
        }
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = i + 1; j < N; ++j)
                if (four[i] != 0 && four[i] == four[j])
                    require(eight[i] == eight[j], "a 4-connected class was split by 8-connectivity");
    };

    for (unsigned mask = 0; mask < 512; ++mask) {
        std::array<std::intptr_t, 9> keys{};
        for (std::size_t i = 0; i < keys.size(); ++i) keys[i] = (mask >> i) & 1u;
        for (std::uint8_t background : {0, 1}) check(keys, 3, background, true);
    }
    for (int code = 0; code < 729; ++code) {
        std::array<std::intptr_t, 6> keys{};
        int digits = code;
        for (auto& key : keys) {
            key = digits % 3;
            digits /= 3;
        }
        for (std::uint8_t background : {0, 1}) check(keys, 3, background, false);
    }
}

void check_fft_adjoint_and_lucy_crop() {
    using namespace slimcv;
    constexpr int rows = 4, cols = 7, size = rows * cols;
    using Image = std::array<double, size>;
    Image u{}, v{};
    for (int i = 0; i < size; ++i) {
        u[i] = (i * 7 % 19 - 9) / 8.0;
        v[i] = (i * 5 % 17 - 8) / 4.0;
    }

    for (const int kr : {2, 3}) {
        for (const int kc : {2, 3}) {
            constexpr std::array<double, 9> taps{1, 4, 2, 3, 7, 9, 2, 11, 5};
            const int ay = (kr - 1) / 2, ax = (kc - 1) / 2;
            std::array<Image, size> matrix{};
            for (int out = 0; out < size; ++out) {
                for (int in = 0; in < size; ++in) {
                    const int ky = out / cols - in / cols + ay;
                    const int kx = out % cols - in % cols + ax;
                    if (ky >= 0 && ky < kr && kx >= 0 && kx < kc) matrix[out][in] = taps[ky * kc + kx];
                }
            }
            const auto fft_same = [&](const Image& input, bool transpose) {
                const int height = rows + kr - 1, width = cols + kc - 1;
                const std::vector<std::size_t> shape{std::size_t(height), std::size_t(width)}, axes{0, 1};
                std::vector<double> real(height * width), kernel(real.size());
                for (int y = 0; y < rows; ++y)
                    std::copy_n(input.data() + y * cols, cols, real.data() + y * width);
                for (int y = 0; y < kr; ++y)
                    for (int x = 0; x < kc; ++x)
                        kernel[y * width + x] = taps[transpose ? kr * kc - 1 - (y * kc + x) : y * kc + x];
                std::vector<std::complex<double>> spectrum(height * (width / 2 + 1)), weights(spectrum.size());
                detail::fft_r2c(shape, axes, real.data(), spectrum.data(), 1);
                detail::fft_r2c(shape, axes, kernel.data(), weights.data(), 1);
                for (std::size_t i = 0; i < spectrum.size(); ++i) spectrum[i] *= weights[i];
                detail::fft_c2r(shape, axes, spectrum.data(), real.data(), 1);
                const int sy = transpose ? kr - 1 - ay : ay, sx = transpose ? kc - 1 - ax : ax;
                Image result{};
                for (int y = 0; y < rows; ++y)
                    std::copy_n(real.data() + (y + sy) * width + sx, cols, result.data() + y * cols);
                return result;
            };
            const auto forward = fft_same(u, false), transpose = fft_same(v, true);
            for (int i = 0; i < size; ++i) {
                const double hu = std::inner_product(matrix[i].begin(), matrix[i].end(), u.begin(), 0.0);
                double htv = 0;
                for (int j = 0; j < size; ++j) htv += matrix[j][i] * v[j];
                require(std::abs(forward[i] - hu) < 1e-11, "FFT forward same crop differs from H");
                require(std::abs(transpose[i] - htv) < 1e-11, "FFT flipped-kernel crop differs from H transpose");
            }
            const double lhs = std::inner_product(forward.begin(), forward.end(), v.begin(), 0.0);
            const double rhs = std::inner_product(u.begin(), u.end(), transpose.begin(), 0.0);
            require(std::abs(lhs - rhs) < 1e-11, "FFT forward and transpose violate the adjoint identity");
        }
    }

    Image image{}, initial{};
    initial.fill(.5);
    for (int i = 0; i < size; ++i) image[i] = (1 + i * 7 % 19) / 8.0;
    const auto lucy = [&](std::span<const double> taps, int kr, int kc) {
        const auto spatial_same = [&](const Image& input, bool flip) {
            Image result{};
            for (int y = 0; y < rows; ++y)
                for (int x = 0; x < cols; ++x)
                    for (int j = 0; j < kr; ++j)
                        for (int i = 0; i < kc; ++i) {
                            const int sy = y + (kr - 1) / 2 - j, sx = x + (kc - 1) / 2 - i;
                            if (sy >= 0 && sy < rows && sx >= 0 && sx < cols)
                                result[y * cols + x] += input[sy * cols + sx] *
                                    taps[flip ? kr * kc - 1 - (j * kc + i) : j * kc + i];
                        }
            return result;
        };
        const auto blurred = spatial_same(initial, false);
        Image ratio{}, actual{};
        for (int i = 0; i < size; ++i) ratio[i] = image[i] / (blurred[i] + 1e-12);
        const auto correction = spatial_same(ratio, true);
        require(richardson_lucy(image.data(), taps.data(), actual.data(), rows, cols, kr, kc, 1, false, 0.0),
                "Richardson-Lucy rejected a positive PSF fixture");
        for (int i = 0; i < size; ++i)
            require(std::abs(actual[i] - .5 * correction[i]) < 1e-12,
                    "Richardson-Lucy iteration differs from two spatial same convolutions");
    };
    constexpr std::array<double, 6> separable{.0625, .125, .0625, .1875, .375, .1875};
    constexpr std::array<double, 9> full_rank{.125, .0625, .125, .0625, .1875, .0625, .125, .0625, .1875};
    lucy(separable, 2, 3);
    lucy(full_rank, 3, 3);
}

void check_rectangular_extrema() {
    using namespace slimcv;
    constexpr int rows = 7, cols = 65, ry = 1, rx = 8;
    const std::vector<std::size_t> shape{rows, cols};
    MorphologyFootprint rectangle;
    rectangle.scipy_separable = true;
    for (int y = -ry; y <= ry; ++y)
        for (int x = -rx; x <= rx; ++x)
            rectangle.offsets.insert(rectangle.offsets.end(), {y, x});
    const std::vector<MorphologyFootprint> footprint{rectangle};

    const auto check = [&]<class T>(PixelType type) {
        std::array<T, rows * cols> image{}, actual{};
        for (bool erode : {true, false}) {
            for (int y = 0; y < rows; ++y) {
                for (int x = 0; x < cols; ++x) {
                    if constexpr (std::is_same_v<T, std::uint8_t>) {
                        const bool band = y >= 1 && y <= 5 && ((x >= 7 && x <= 28) || x >= 49);
                        image[y * cols + x] = erode ? band : !band;
                    } else {
                        image[y * cols + x] = T((y * 53 + x * 73 + x * y * 17) % 211 - 105);
                    }
                }
            }
            morphology_into(image.data(), actual.data(), type, type, shape, footprint,
                            erode ? MorphologyOp::erosion : MorphologyOp::dilation, MorphologyMode::ignore);
            for (int y = 0; y < rows; ++y) {
                for (int x = 0; x < cols; ++x) {
                    T expected = image[y * cols + x];
                    for (int j = std::max(0, y - ry); j <= std::min(rows - 1, y + ry); ++j)
                        for (int i = std::max(0, x - rx); i <= std::min(cols - 1, x + rx); ++i)
                            expected = erode ? std::min(expected, image[j * cols + i])
                                             : std::max(expected, image[j * cols + i]);
                    require(actual[y * cols + x] == expected, "rectangular morphology differs from window extrema");
                }
            }
        }
    };
    // A 17-wide footprint on a 65-wide image crosses a packed word and leaves a partial extrema block.
    check.template operator()<std::int16_t>(PixelType::int16);
    check.template operator()<std::uint8_t>(PixelType::boolean);
}

void check_watershed_relabeling() {
    using namespace slimcv;
    using Label = std::int32_t;
    const std::array<std::size_t, 2> shape{3, 7};
    const std::array<double, 21> plateau{};
    const std::array<Label, 21> markers{
        3, 0, 0, 0, 0, 0, 8,
        0, 0, 0, 0, 0, 0, 0,
        3, 0, 0, 0, 0, 0, 8};
    const std::array<std::uint8_t, 21> mask{
        1, 1, 1, 1, 1, 1, 1,
        1, 1, 0, 0, 0, 1, 1,
        1, 1, 1, 1, 1, 1, 1};
    const auto relabel = [](Label label) -> Label { return label == 0 ? 0 : label == 3 ? 91 : -7; };
    std::array<Label, 21> renamed{}, labels{}, transformed{};
    std::transform(markers.begin(), markers.end(), renamed.begin(), relabel);
    for (bool line : {false, true}) {
        watershed_into(plateau.data(), markers.data(), mask.data(), labels.size(),
                       shape.data(), shape.size(), 0.0, line, labels.data());
        watershed_into(plateau.data(), renamed.data(), mask.data(), labels.size(),
                       shape.data(), shape.size(), 0.0, line, transformed.data());
        for (std::size_t i = 0; i < labels.size(); ++i) {
            require(labels[i] == 0 || labels[i] == 3 || labels[i] == 8, "watershed produced an unknown marker");
            require(transformed[i] == relabel(labels[i]), "watershed changed under injective marker relabeling");
            if (!mask[i]) require(labels[i] == 0, "watershed entered a mask hole");
            if (markers[i]) require(labels[i] == markers[i], "watershed changed a repeated seed label");
        }
    }

    const std::array<std::size_t, 1> length{5};
    const std::array<double, 5> flat{};
    const std::array<Label, 5> seeds{8, 0, 0, 0, 3};
    std::array<Label, 5> result{};
    for (bool line : {false, true}) {
        watershed_into(flat.data(), seeds.data(), nullptr, seeds.size(),
                       length.data(), length.size(), 0.0, line, result.data());
        require(result == std::array<Label, 5>{8, 8, line ? 0 : 8, 3, 3},
                "flat watershed tie winner or watershed line location differs");
    }
}

} // namespace

int main() {
    try {
        check_morphology();
        check_shortest_paths();
        check_rag();
        check_tv_adjoint();
        check_stencil_laws();
        check_rank_median_laws();
        check_component_laws();
        check_fft_adjoint_and_lucy_crop();
        check_rectangular_extrema();
        check_watershed_relabeling();
    } catch (const std::exception& error) {
        std::cerr << "Graph and algebra proof failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
