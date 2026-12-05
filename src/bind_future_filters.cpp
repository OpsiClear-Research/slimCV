#ifdef SLIMCV_FUTURE_FILTERS_STANDALONE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif

#include "slimcv/future_filters.hpp"
#include "slimcv/draw_polygon.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <limits>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace {
using slimcv::SegmentLabel;

bool supported_arrays(const slimcv::bindings::array& labels, const slimcv::bindings::array& features) {
    if (labels.ndim() < 1 || features.ndim() != labels.ndim() + 1 ||
        !(labels.flags() & slimcv::bindings::array::c_style) || !(features.flags() & slimcv::bindings::array::c_style) ||
        !bindings::is_aligned(labels) || !bindings::is_native_byteorder(labels.dtype()))
        return false;
    for (Py_ssize_t axis = 0; axis < labels.ndim(); ++axis)
        if (labels.shape(axis) != features.shape(axis)) return false;
    return true;
}

nb::object gather_training(const slimcv::bindings::array& labels, const slimcv::bindings::array& features) {
    if (!supported_arrays(labels, features)) return nb::none();
    const auto kind = labels.dtype().kind();
    const auto item = labels.itemsize();
    SegmentLabel type;
    switch (item) {
        case 1: type = kind == 'i' ? SegmentLabel::i8 : SegmentLabel::u8; break;
        case 2: type = kind == 'i' ? SegmentLabel::i16 : SegmentLabel::u16; break;
        case 4: type = kind == 'i' ? SegmentLabel::i32 : SegmentLabel::u32; break;
        case 8: type = kind == 'i' ? SegmentLabel::i64 : SegmentLabel::u64; break;
        default: return nb::none();
    }
    if (kind != 'i' && kind != 'u' && kind != 'b') return nb::none();
    if (kind == 'b' && item != 1) return nb::none();
    // Raw copies preserve numeric dtype metadata and byte order. Reference
    // dtypes need NumPy's reference-counted indexing path.
    const auto feature_kind = features.dtype().kind();
    if (feature_kind != 'b' && feature_kind != 'i' && feature_kind != 'u' &&
        feature_kind != 'f' && feature_kind != 'c') return nb::none();
    const auto width = features.shape(features.ndim() - 1);
    const auto feature_item = features.itemsize();
    if (width > std::numeric_limits<Py_ssize_t>::max() / feature_item) return nb::none();
    bindings::check_array_storage(labels);
    bindings::check_array_storage(features);
    const auto label_dtype = labels.dtype();
    const auto feature_dtype = features.dtype();
    const auto label_ndim = labels.ndim();
    const auto* label_input = labels.data();
    const auto count = static_cast<std::size_t>(labels.size());
    std::vector<std::size_t> selected;
    {
        nb::gil_scoped_release release;
        selected = slimcv::segment_positive_indices(label_input, count, type);
    }
    const auto selected_count = static_cast<Py_ssize_t>(selected.size());
    const Py_ssize_t data_shape[]{selected_count, width};
    const Py_ssize_t target_shape[]{selected_count};
    auto data = bindings::empty_c_array(feature_dtype, data_shape, 2);
    auto target = bindings::empty_c_array(label_dtype, target_shape, 1);
    // Revalidate after NumPy allocations before taking raw pointers.
    if (!supported_arrays(labels, features) || labels.ndim() != label_ndim ||
        static_cast<std::size_t>(labels.size()) != count ||
        !labels.dtype().is(label_dtype) || !features.dtype().is(feature_dtype) ||
        features.shape(features.ndim() - 1) != width || features.itemsize() != feature_item)
        throw nb::value_error("segment training arrays changed during allocation");
    bindings::check_array_storage(labels);
    bindings::check_array_storage(features);
    label_input = labels.data();
    const auto* feature_input = features.data();
    auto* data_output = data.mutable_data();
    auto* target_output = target.mutable_data();
    if (!selected.empty()) {
        nb::gil_scoped_release release;
        slimcv::segment_gather_rows(selected, feature_input,
            static_cast<std::size_t>(width * feature_item), label_input,
            static_cast<std::size_t>(item), data_output, target_output);
    }
    return nb::make_tuple(std::move(data), std::move(target));
}

nb::object threshold_histogram(const slimcv::bindings::array& image) {
    if (image.ndim() != 2 || !image.size() || image.dtype().kind() != 'u' ||
        image.itemsize() != 1 || !(image.flags() & slimcv::bindings::array::c_style)) return nb::none();
    bindings::check_array_storage(image);
    const auto* input = static_cast<const std::uint8_t*>(image.data());
    const auto height = static_cast<std::size_t>(image.shape(0));
    const auto width = static_cast<std::size_t>(image.shape(1));
    std::array<std::uint64_t, 256> histogram;
    {
        nb::gil_scoped_release release;
        histogram = slimcv::histogram_u8(input, height, width);
    }
    std::size_t first = 0, last = histogram.size() - 1;
    while (!histogram[first]) ++first;
    while (!histogram[last]) --last;
    slimcv::bindings::array_t<std::int64_t> counts(last - first + 1), centers(last - first + 1);
    for (auto i = first; i <= last; ++i) {
        counts.mutable_data()[i - first] = static_cast<std::int64_t>(histogram[i]);
        centers.mutable_data()[i - first] = static_cast<std::int64_t>(i);
    }
    return nb::make_tuple(counts, centers);
}

bool stamp_polygon(const std::vector<double>& rows, const std::vector<double>& columns,
                   const std::array<std::intptr_t, 2>& first,
                   const std::array<std::intptr_t, 2>& last,
                   slimcv::bindings::array_t<std::intptr_t, slimcv::bindings::array::c_style> output,
                   std::intptr_t label) {
    if (rows.size() != columns.size() || output.ndim() != 2 || !output.writeable())
        throw nb::value_error("invalid segment polygon buffers");
    bindings::check_array_storage(output);
    if (!bindings::is_aligned(output))
        throw nb::value_error("unaligned segment polygon output");
    auto* destination = output.mutable_data();
    const auto height = static_cast<std::size_t>(output.shape(0));
    const auto width = static_cast<std::size_t>(output.shape(1));
    slimcv::detail::DrawPolygonPlan plan;
    nb::gil_scoped_release release;
    if (!slimcv::detail::draw_polygon_prepare(
            {rows.data(), columns.data(), rows.size()}, {first, last},
            plan, slimcv::get_num_threads())) return false;
    slimcv::segment_stamp_polygon(plan, height, width, label, destination);
    return true;
}
}

void bind_future_filters(nb::module_& module) {
    module.def("segment_gather_training", &gather_training,
        nb::arg("labels").noconvert(), nb::arg("features").noconvert());
    module.def("threshold_panel_histogram", &threshold_histogram, nb::arg("image").noconvert());
    module.def("segment_stamp_polygon", &stamp_polygon, nb::arg("rows"), nb::arg("columns"),
        nb::arg("first"), nb::arg("last"), nb::arg("output").noconvert(), nb::arg("label"));
}

#ifdef SLIMCV_FUTURE_FILTERS_STANDALONE
NB_MODULE(_future_filters_core, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_future_filters(module);
    module.def("set_num_threads", &slimcv::set_num_threads);
    module.def("has_avx2", &slimcv::has_avx2);
}
#endif
