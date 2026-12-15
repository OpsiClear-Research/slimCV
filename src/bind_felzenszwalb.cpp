#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/unique_ptr.h>
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "slimcv/felzenszwalb.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace slimcv {
bool felzenszwalb_byte_gray_has_ties(std::ptrdiff_t edge_count);
void felzenszwalb_labels_u32_into(const double*, const std::uint32_t*, std::ptrdiff_t*,
                                 std::ptrdiff_t, std::ptrdiff_t, double, std::ptrdiff_t);
}

namespace {

using Index = std::ptrdiff_t;
constexpr bindings::ViewRequirements input_requirements{.allow_buffers = false};
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == sizeof(std::uint64_t));

struct RadixEdge {
    std::uint32_t key;
    std::uint32_t index;
};

std::unique_ptr<std::uint32_t[]> unique_cost_order(const double* costs, Index count, double scale, bool& finite) {
    if (static_cast<std::uint64_t>(count) > std::numeric_limits<std::uint32_t>::max()) {
        finite = std::all_of(costs, costs + count, [](double v) { return std::isfinite(v); });
        return {};
    }

    constexpr unsigned bits = 11;
    constexpr unsigned buckets = 1u << bits;
    constexpr unsigned passes = 3;
    constexpr auto mask = buckets - 1;
    std::array<std::array<std::uint32_t, buckets>, passes> histograms{};
    std::unique_ptr<RadixEdge[]> edges(new RadixEdge[count]);
    std::unique_ptr<RadixEdge[]> scratch(new RadixEdge[count]);
    for (Index i = 0; i < count; ++i) {
        // The costs are nonnegative square roots. Their leading IEEE bits
        // give a monotone radix key without a floating-point conversion.
        std::uint64_t cost_bits;
        std::memcpy(&cost_bits, costs + i, sizeof(cost_bits));
        const auto key = static_cast<std::uint32_t>(cost_bits >> 32) & UINT32_C(0x7fffffff);
        if (key >= UINT32_C(0x7ff00000)) {
            finite = false;
            return {};
        }
        edges[i] = {key, static_cast<std::uint32_t>(i)};
        for (unsigned pass = 0; pass < passes; ++pass)
            ++histograms[pass][(key >> (pass * bits)) & mask];
    }

    finite = true;
    for (unsigned pass = 0; pass < passes; ++pass) {
        auto& positions = histograms[pass];
        if (std::find(positions.begin(), positions.end(), count) != positions.end())
            continue;
        std::uint32_t offset = 0;
        for (auto& position : positions) {
            const auto frequency = position;
            position = offset;
            offset += frequency;
        }
        const auto shift = pass * bits;
        for (Index i = 0; i < count; ++i) {
            const auto edge = edges[i];
            scratch[positions[(edge.key >> shift) & mask]++] = edge;
        }
        edges.swap(scratch);
    }
    scratch.reset();

    // Refine truncated-key collisions with the original double costs. True nonzero ties
    // require NumPy's runtime-specific argsort order; zero-cost ties are order-invariant
    // whenever scale > 0 because every zero-cost edge merges unconditionally first.
    const bool zero_invariant = scale > 0.0;
    for (Index first = 0; first + 1 < count;) {
        Index end = first + 1;
        if (edges[first].key == edges[end].key) {
            if (edges[first].key == 0 && zero_invariant) {
                while (end < count && edges[end].key == 0)
                    ++end;
                bool any_nonzero = false;
                for (Index i = first; i < end; ++i) {
                    if (costs[edges[i].index] != 0.0) {
                        any_nonzero = true;
                        break;
                    }
                }
                if (any_nonzero) {
                    const auto less = [&](RadixEdge a, RadixEdge b) {
                        return costs[a.index] < costs[b.index];
                    };
                    std::sort(edges.get() + first, edges.get() + end, less);
                    for (Index i = first + 1; i < end; ++i) {
                        if (costs[edges[i].index] > 0.0 &&
                            costs[edges[i - 1].index] == costs[edges[i].index])
                            return {};
                    }
                }
            } else {
                if (costs[edges[first].index] == costs[edges[end].index])
                    return {};
                while (end < count && edges[first].key == edges[end].key)
                    ++end;
                const auto less = [&](RadixEdge a, RadixEdge b) {
                    return costs[a.index] < costs[b.index];
                };
                if (end - first == 2) {
                    if (less(edges[first + 1], edges[first]))
                        std::swap(edges[first], edges[first + 1]);
                } else {
                    std::sort(edges.get() + first, edges.get() + end, less);
                }
                for (Index i = first + 1; i < end; ++i)
                    if (costs[edges[i - 1].index] == costs[edges[i].index])
                        return {};
            }
        }
        first = end;
    }
    std::unique_ptr<std::uint32_t[]> order(new std::uint32_t[count]);
    for (Index i = 0; i < count; ++i)
        order[i] = edges[i].index;
    return order;
}

} // namespace

void bind_felzenszwalb(nb::module_& module) {
    module.def("felzenszwalb_prepared", [](const slimcv::bindings::array& image, double scale,
                                         std::ptrdiff_t min_size, bool byte_gray) -> nb::object {
        const auto dtype = image.dtype();
        if (!slimcv::bindings::is_exact_ndarray(image) ||
            dtype.char_() != 'd' || !dtype.equal(slimcv::bindings::dtype::of<double>()) ||
            slimcv::bindings::has_metadata(dtype) || !(image.flags() & slimcv::bindings::array::c_style) ||
            !image.writeable() || reinterpret_cast<std::uintptr_t>(image.data()) % alignof(double)) {
            throw nb::type_error("felzenszwalb requires writable contiguous float64 storage");
        }
        if (image.ndim() != 3 || image.size() == 0 || image.shape(2) > 3 ||
            image.size() > std::numeric_limits<std::ptrdiff_t>::max() / 4 || !std::isfinite(scale)) {
            throw nb::value_error("invalid felzenszwalb image or scale");
        }
        slimcv::bindings::check_array_storage(image);
        constexpr auto input_changed = "felzenszwalb input changed during allocation";
        const bindings::ValidatedView input(image, slimcv::bindings::dtype::of<double>(), input_changed, input_requirements);
        const auto* shape = input.shape_data();
        const auto height = shape[0], width = shape[1], channels = shape[2];
        const auto count = slimcv::felzenszwalb_edge_count(height, width);
        auto costs = bindings::empty_c_array<double>(&count, 1);
        if (!image.writeable() || !bindings::is_exact_ndarray(image))
            throw nb::value_error(input_changed);
        input.validate();
        const bindings::ValidatedView cost_view(costs, slimcv::bindings::dtype::of<double>(),
            "felzenszwalb costs changed during output allocation", input_requirements);
        const auto* values = static_cast<const double*>(input.data());
        auto* weights = costs.mutable_data();
        bool finite;
        std::unique_ptr<std::uint32_t[]> native_order;
        {
            nb::gil_scoped_release release;
            slimcv::felzenszwalb_costs_into(values, weights, height, width, channels);
            if (byte_gray && channels == 1 && slimcv::felzenszwalb_byte_gray_has_ties(count)) {
                finite = std::all_of(weights, weights + count, [](double v) { return std::isfinite(v); });
            } else {
                native_order = unique_cost_order(weights, count, scale, finite);
            }
        }
        if (!finite) return nb::none();

        // Equal-cost edges retain the runtime's NumPy quicksort tie ordering.
        std::optional<bindings::ValidatedView> sorted_indices;
        if (!native_order) {
            const auto numpy_order = nb::cast<slimcv::bindings::array>(costs.attr("argsort")());
            constexpr auto invalid_order = "felzenszwalb argsort returned invalid index array";
            if (!bindings::is_exact_ndarray(numpy_order) || !bindings::shapes_equal(numpy_order, &count, 1))
                throw nb::value_error(invalid_order);
            sorted_indices.emplace(numpy_order, slimcv::bindings::dtype::of<Index>(),
                "felzenszwalb argsort changed during output allocation", input_requirements);
            sorted_indices->validate(invalid_order);
            constexpr auto costs_changed = "felzenszwalb costs changed during argsort";
            if (!costs.writeable()) throw nb::value_error(costs_changed);
            cost_view.validate(costs_changed);
        }
        const Py_ssize_t out_shape[]{height, width};
        auto output = bindings::empty_c_array<Index>(out_shape);
        if (!costs.writeable()) throw nb::value_error("felzenszwalb costs changed during output allocation");
        cost_view.validate();
        weights = costs.mutable_data();
        const Index* indices = nullptr;
        if (sorted_indices) {
            sorted_indices->validate();
            indices = static_cast<const Index*>(sorted_indices->data());
        }
        auto* labels = output.mutable_data();
        {
            nb::gil_scoped_release release;
            if (native_order) {
                slimcv::felzenszwalb_labels_u32_into(weights, native_order.get(), labels, height, width, scale, min_size);
            } else {
                if (std::any_of(indices, indices + count,
                        [count](Index idx) { return idx < 0 || idx >= count; }))
                    throw std::invalid_argument("felzenszwalb argsort index out of bounds");
                slimcv::felzenszwalb_labels_into(weights, indices, labels, height, width, scale, min_size);
            }
        }
        return output;
    }, nb::arg("image").noconvert(), nb::arg("scale"), nb::arg("min_size"),
       nb::arg("byte_gray") = false);
}
