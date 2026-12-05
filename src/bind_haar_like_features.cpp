#include "slimcv/haar_like_features.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <limits>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace slimcv {
void haar_generated_strided_values(const void*, PixelType, int, int, std::ptrdiff_t,
                                   std::ptrdiff_t, HaarKind, void*, std::size_t);
void haar_selected_strided_values(const void*, PixelType, int, int, std::ptrdiff_t,
                                  std::ptrdiff_t, const HaarLikeFeature*, void*, std::size_t);
}
namespace {
using namespace slimcv;

std::size_t checked_total(std::size_t total, std::size_t next) {
    constexpr auto limit = std::numeric_limits<Py_ssize_t>::max() / sizeof(std::uint64_t);
    if (next > limit - total) {
        throw std::overflow_error("Haar output exceeds addressable array storage");
    }
    return total + next;
}

std::vector<HaarKind> parse_kinds(nb::handle sequence) {
    const auto tuple = bindings::snapshot_sequence_tuple(sequence, "Haar feature kinds sequence required");
    std::vector<HaarKind> kinds;
    kinds.reserve(tuple.size());
    for (nb::handle item : tuple) {
        kinds.push_back(nb::cast<HaarKind>(item));
    }
    return kinds;
}

std::pair<std::vector<std::size_t>, std::size_t>
counts(int width, int height, const std::vector<HaarKind>& kinds) {
    std::vector<std::size_t> sizes;
    std::size_t total = 0;
    for (auto kind : kinds) {
        const auto size = haar_feature_count(width, height, kind);
        total = checked_total(total, size);
        sizes.push_back(size);
    }
    return {std::move(sizes), total};
}

nb::tuple coordinates(int width, int height, nb::handle kinds_handle,
                      const nb::tuple& names) {
    const auto kinds = parse_kinds(kinds_handle);
    if (kinds.size() != names.size() || kinds.empty()) {
        throw nb::value_error("not enough values to unpack (expected 2, got 0)");
    }
    const auto [sizes, total] = counts(width, height, kinds);
    const auto count = static_cast<Py_ssize_t>(total);
    const auto object_dtype = slimcv::bindings::dtype::of<PyObject*>();
    const slimcv::bindings::array::ShapeContainer shape{count};
    const slimcv::bindings::array::StridesContainer strides{count ? static_cast<Py_ssize_t>(sizeof(PyObject*)) : 0};
    // NumPy initializes object slots to null when the native constructor owns the data.
    // In particular, unfilled slots remain safe if building a Python rectangle throws.
    slimcv::bindings::array coordinates(object_dtype, shape, strides);
    slimcv::bindings::array labels(object_dtype, shape, strides);
    auto** boxes = static_cast<PyObject**>(coordinates.mutable_data());
    auto** types = static_cast<PyObject**>(labels.mutable_data());
    for (std::size_t k = 0; k < kinds.size(); ++k) {
        std::vector<HaarLikeFeature> features(sizes[k]);
        haar_coordinates(width, height, kinds[k], features.data(), features.size());
        const auto blocks = haar_rectangle_count(kinds[k]);
        const nb::handle type = names[k];
        for (const auto& feature : features) {
            nb::list rectangles;
            for (std::size_t i = 0; i < blocks; ++i) {
                const auto& box = feature.rectangles[i];
                nb::list endpoints;
                endpoints.append(nb::make_tuple(box.top, box.left));
                endpoints.append(nb::make_tuple(box.bottom, box.right));
                rectangles.append(endpoints);
            }
            *boxes++ = rectangles.release().ptr();
            *types++ = type.inc_ref().ptr();
        }
    }
    return nb::make_tuple(std::move(coordinates), std::move(labels));
}

PixelType haar_pixel_type(const slimcv::bindings::dtype& dtype) {
    if (dtype.char_() == 'g') throw nb::type_error("No matching signature found");
    return slimcv::bindings::pixel_type(dtype);
}

struct Prepared {
    const void* data;
    PixelType type;
    int width, height;
    bool contiguous;
    std::ptrdiff_t row_stride, col_stride;
};

Prepared prepared(const slimcv::bindings::array& image) {
    if (image.ndim() != 2 ||
        !slimcv::bindings::is_aligned(image) ||
        image.shape(0) >= std::numeric_limits<int>::max() ||
        image.shape(1) >= std::numeric_limits<int>::max()) {
        throw nb::value_error("Expected an aligned two-dimensional Haar ROI");
    }
    bindings::check_array_storage(image);
    return {image.data(), haar_pixel_type(image.dtype()), static_cast<int>(image.shape(1)),
            static_cast<int>(image.shape(0)), bool(image.flags() & slimcv::bindings::array::c_style),
            image.strides(0), image.strides(1)};
}

slimcv::bindings::array new_values(PixelType type, std::size_t count) {
    const auto size = static_cast<Py_ssize_t>(checked_total(0, count));
    if (type == PixelType::float32) return slimcv::bindings::array_t<float>(size);
    if (type == PixelType::float64) return slimcv::bindings::array_t<double>(size);
    return slimcv::bindings::array_t<std::int64_t>(size);
}

slimcv::bindings::array generated(const slimcv::bindings::array& image, nb::handle kinds_handle) {
    const auto kinds = parse_kinds(kinds_handle);
    auto input = prepared(image);
    const auto in_dtype = image.dtype();
    const Py_ssize_t in_shape[]{input.height, input.width};
    const auto [sizes, total] = counts(input.width, input.height, kinds);
    if (!total) {
        throw nb::value_error("need at least one array to concatenate");
    }
    auto result = new_values(input.type, total);
    bindings::revalidate_array(image, in_dtype, in_shape, 2, input.contiguous, true, false, false,
                               "Haar input changed during allocation");
    if (image.strides(0) != input.row_stride || image.strides(1) != input.col_stride)
        throw nb::value_error("Haar strides changed during allocation");
    input.data = image.data();
    auto* output = static_cast<unsigned char*>(result.mutable_data());
    const auto itemsize = result.itemsize();
    nb::gil_scoped_release release;
    for (std::size_t k = 0; k < kinds.size(); ++k) {
        if (input.contiguous)
            haar_generated_values(input.data, input.type, input.width, input.height, kinds[k], output, sizes[k]);
        else
            haar_generated_strided_values(input.data, input.type, input.width, input.height,
                input.row_stride, input.col_stride, kinds[k], output, sizes[k]);
        output += sizes[k] * itemsize;
    }
    return result;
}

slimcv::bindings::array selected(const slimcv::bindings::array& image, nb::handle kinds_handle,
                   nb::handle rows_handle) {
    auto input = prepared(image);
    const auto in_dtype = image.dtype();
    const Py_ssize_t in_shape[]{input.height, input.width};
    const auto kinds = parse_kinds(kinds_handle);
    const auto rows = bindings::snapshot_sequence_tuple(rows_handle, "Haar feature rectangles sequence required");
    if (rows.size() != kinds.size()) {
        throw nb::value_error("Inconsistent Haar feature selection");
    }
    std::vector<HaarLikeFeature> features;
    features.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        HaarLikeFeature feature{kinds[i], {}};
        const auto count = haar_rectangle_count(feature.kind);
        const auto rects = bindings::snapshot_sequence_tuple(rows[i], "Haar rectangle sequence required");
        if (rects.size() != count) {
            throw nb::value_error("Haar feature has too few rectangles");
        }
        for (std::size_t j = 0; j < count; ++j) {
            const auto box = bindings::snapshot_sequence_tuple(rects[j], "Haar rectangle coordinates required");
            if (box.size() != 4) {
                throw nb::type_error("Haar rectangle requires four coordinates");
            }
            feature.rectangles[j] = {nb::cast<int>(box[0]), nb::cast<int>(box[1]), nb::cast<int>(box[2]), nb::cast<int>(box[3])};
        }
        features.push_back(feature);
    }
    auto result = new_values(input.type, features.size());
    bindings::revalidate_array(image, in_dtype, in_shape, 2, input.contiguous, true, false, false,
                               "Haar input changed during allocation");
    if (image.strides(0) != input.row_stride || image.strides(1) != input.col_stride)
        throw nb::value_error("Haar strides changed during allocation");
    input.data = image.data();
    auto* output = result.mutable_data();
    nb::gil_scoped_release release;
    if (input.contiguous)
        haar_selected_values(input.data, input.type, input.width, input.height,
                             features.data(), output, features.size());
    else
        haar_selected_strided_values(input.data, input.type, input.width, input.height,
            input.row_stride, input.col_stride, features.data(), output, features.size());
    return result;
}
} // namespace

void bind_haar_like_features(nb::module_& module) {
    nb::enum_<HaarKind>(module, "_HaarKind")
        .value("two_x", HaarKind::two_x).value("two_y", HaarKind::two_y)
        .value("three_x", HaarKind::three_x).value("three_y", HaarKind::three_y)
        .value("four", HaarKind::four);
    module.def("haar_coordinates", &coordinates);
    module.def("haar_generated_values", &generated);
    module.def("haar_selected_values", &selected);
}
