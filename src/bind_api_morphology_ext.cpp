#include "bind_api_common.hpp"
#include "slimcv/distance_transform.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

std::vector<std::size_t> to_size_shape(const b::array& arr, const char* caller) {
    if (arr.ndim() <= 0) {
        throw nb::value_error((std::string(caller) + " requires at least 1 dimension").c_str());
    }
    std::vector<std::size_t> shape(static_cast<std::size_t>(arr.ndim()));
    for (Py_ssize_t d = 0; d < arr.ndim(); ++d) {
        shape[static_cast<std::size_t>(d)] = static_cast<std::size_t>(arr.shape(d));
    }
    return shape;
}

std::vector<Py_ssize_t> to_py_shape(const std::vector<std::size_t>& shape) {
    std::vector<Py_ssize_t> out(shape.size());
    for (std::size_t d = 0; d < shape.size(); ++d) {
        out[d] = static_cast<Py_ssize_t>(shape[d]);
    }
    return out;
}

std::vector<double> parse_sampling(nb::handle obj, std::size_t ndim) {
    if (obj.is_none()) {
        return {};
    }
    auto raw = b::as_c_array<double>(b::as_array(obj));
    if (raw.ndim() == 0) {
        return std::vector<double>(ndim, raw.data()[0]);
    }
    if (raw.ndim() != 1 || static_cast<std::size_t>(raw.size()) != ndim) {
        throw nb::value_error("sampling must be a scalar or 1D sequence matching input.ndim");
    }
    return {raw.data(), raw.data() + ndim};
}

b::array prepare_user_out(nb::handle out_obj, const std::vector<Py_ssize_t>& expected_shape) {
    if (!PyArray_Check(out_obj.ptr())) {
        throw nb::type_error("output buffer must be a numpy.ndarray");
    }
    auto arr = nb::borrow<b::array>(out_obj);
    if ((arr.flags() & NPY_ARRAY_WRITEABLE) == 0) {
        throw nb::value_error("output array is read-only");
    }
    if (!b::shapes_equal(arr, expected_shape.data(), static_cast<Py_ssize_t>(expected_shape.size()))) {
        throw nb::value_error("output array has unexpected shape");
    }
    b::check_array_storage_with_buffers(arr);
    return arr;
}

bool is_direct_c_buffer(const b::array& arr, int expected_typenum, const b::array& input) {
    return b::is_aligned_c(arr) &&
           b::is_native_byteorder(arr.dtype()) &&
           arr.dtype().num() == expected_typenum &&
           !b::spans_overlap(arr, input);
}

void copy_to_user_out(const b::array& src, b::array& dst) {
    if (PyArray_CopyInto(dst.array_ptr(), src.array_ptr()) < 0) {
        throw nb::python_error();
    }
}

nb::object distance_transform_edt_py(
    nb::handle input_obj,
    nb::handle sampling_obj,
    bool return_distances,
    bool return_indices,
    nb::handle distances_obj,
    nb::handle indices_obj) {
    if (!return_distances && !return_indices) {
        throw nb::value_error("at least one of return_distances/return_indices must be True");
    }
    auto mask_arr = b::as_c_array<bool>(b::as_array(input_obj));
    const auto shape = to_size_shape(mask_arr, "distance_transform_edt");
    const auto py_shape = to_py_shape(shape);
    const auto sampling = parse_sampling(sampling_obj, shape.size());

    std::vector<Py_ssize_t> idx_shape;
    idx_shape.reserve(py_shape.size() + 1);
    idx_shape.push_back(static_cast<Py_ssize_t>(shape.size()));
    idx_shape.insert(idx_shape.end(), py_shape.begin(), py_shape.end());

    b::array dist_user, dist_work;
    bool dist_is_f32 = false;
    bool dist_copy_back = false;
    if (return_distances) {
        if (distances_obj.is_none()) {
            dist_work = b::alloc_c_array<double>(py_shape);
            dist_user = dist_work;
        } else {
            dist_user = prepare_user_out(distances_obj, py_shape);
            if (is_direct_c_buffer(dist_user, NPY_FLOAT, mask_arr)) {
                dist_work = dist_user;
                dist_is_f32 = true;
            } else if (is_direct_c_buffer(dist_user, NPY_DOUBLE, mask_arr)) {
                dist_work = dist_user;
            } else {
                dist_work = b::alloc_c_array<double>(py_shape);
                dist_copy_back = true;
            }
        }
    }

    b::array idx_user, idx_work;
    bool idx_copy_back = false;
    if (return_indices) {
        if (indices_obj.is_none()) {
            idx_work = b::alloc_c_array<std::int64_t>(idx_shape);
            idx_user = idx_work;
        } else {
            idx_user = prepare_user_out(indices_obj, idx_shape);
            if (is_direct_c_buffer(idx_user, NPY_INT64, mask_arr) &&
                (!return_distances || !b::spans_overlap(idx_user, dist_work))) {
                idx_work = idx_user;
            } else {
                idx_work = b::alloc_c_array<std::int64_t>(idx_shape);
                idx_copy_back = true;
            }
        }
    }

    const auto* mask_ptr = reinterpret_cast<const std::uint8_t*>(mask_arr.data());
    std::int64_t* idx_ptr = return_indices ? static_cast<std::int64_t*>(idx_work.mutable_data()) : nullptr;
    const auto numel = static_cast<std::size_t>(mask_arr.size());

    {
        b::optional_gil_release release(numel >= 4096);
        if (dist_is_f32) {
            float* dist_ptr = return_distances ? static_cast<float*>(dist_work.mutable_data()) : nullptr;
            slimcv::distance_transform_edt_into(mask_ptr, shape, sampling, dist_ptr, idx_ptr);
        } else {
            double* dist_ptr = return_distances ? static_cast<double*>(dist_work.mutable_data()) : nullptr;
            slimcv::distance_transform_edt_into(mask_ptr, shape, sampling, dist_ptr, idx_ptr);
        }
    }

    if (dist_copy_back) copy_to_user_out(dist_work, dist_user);
    if (idx_copy_back) copy_to_user_out(idx_work, idx_user);

    if (return_distances && return_indices) {
        return nb::make_tuple(dist_user, idx_user);
    }
    return return_distances ? nb::object(dist_user) : nb::object(idx_user);
}

slimcv::CdtMetric parse_cdt_metric(const std::string& metric_in) {
    std::string lower;
    lower.reserve(metric_in.size());
    for (unsigned char c : metric_in) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    if (lower == "cityblock" || lower == "taxicab") {
        return slimcv::CdtMetric::cityblock;
    }
    if (lower == "chessboard") {
        return slimcv::CdtMetric::chessboard;
    }
    throw nb::value_error("metric must be 'cityblock', 'taxicab', or 'chessboard'");
}

nb::object distance_transform_cdt_py(
    nb::handle input_obj,
    const std::string& metric_str,
    bool return_distances,
    bool return_indices,
    nb::handle distances_obj,
    nb::handle indices_obj) {
    if (!return_distances && !return_indices) {
        throw nb::value_error("at least one of return_distances/return_indices must be True");
    }
    const auto metric = parse_cdt_metric(metric_str);
    auto mask_arr = b::as_c_array<bool>(b::as_array(input_obj));
    const auto shape = to_size_shape(mask_arr, "distance_transform_cdt");
    const auto py_shape = to_py_shape(shape);

    std::uint64_t sum_extents = 1;
    for (std::size_t s : shape) {
        sum_extents += static_cast<std::uint64_t>(s);
    }
    const bool use_i64_default = sum_extents > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());

    std::vector<Py_ssize_t> idx_shape;
    idx_shape.reserve(py_shape.size() + 1);
    idx_shape.push_back(static_cast<Py_ssize_t>(shape.size()));
    idx_shape.insert(idx_shape.end(), py_shape.begin(), py_shape.end());

    b::array dist_user, dist_work;
    bool dist_is_i64 = use_i64_default;
    bool dist_copy_back = false;
    if (return_distances) {
        if (distances_obj.is_none()) {
            dist_work = use_i64_default ? b::array(b::alloc_c_array<std::int64_t>(py_shape))
                                        : b::array(b::alloc_c_array<std::int32_t>(py_shape));
            dist_user = dist_work;
        } else {
            dist_user = prepare_user_out(distances_obj, py_shape);
            if (is_direct_c_buffer(dist_user, NPY_INT32, mask_arr) && !use_i64_default) {
                dist_work = dist_user;
                dist_is_i64 = false;
            } else if (is_direct_c_buffer(dist_user, NPY_INT64, mask_arr)) {
                dist_work = dist_user;
                dist_is_i64 = true;
            } else {
                dist_work = use_i64_default ? b::array(b::alloc_c_array<std::int64_t>(py_shape))
                                            : b::array(b::alloc_c_array<std::int32_t>(py_shape));
                dist_is_i64 = use_i64_default;
                dist_copy_back = true;
            }
        }
    }

    b::array idx_user, idx_work;
    bool idx_copy_back = false;
    if (return_indices) {
        if (indices_obj.is_none()) {
            idx_work = b::alloc_c_array<std::int64_t>(idx_shape);
            idx_user = idx_work;
        } else {
            idx_user = prepare_user_out(indices_obj, idx_shape);
            if (is_direct_c_buffer(idx_user, NPY_INT64, mask_arr) &&
                (!return_distances || !b::spans_overlap(idx_user, dist_work))) {
                idx_work = idx_user;
            } else {
                idx_work = b::alloc_c_array<std::int64_t>(idx_shape);
                idx_copy_back = true;
            }
        }
    }

    const auto* mask_ptr = reinterpret_cast<const std::uint8_t*>(mask_arr.data());
    std::int64_t* idx_ptr = return_indices ? static_cast<std::int64_t*>(idx_work.mutable_data()) : nullptr;
    const auto numel = static_cast<std::size_t>(mask_arr.size());

    {
        b::optional_gil_release release(numel >= 4096);
        if (dist_is_i64) {
            std::int64_t* dist_ptr = return_distances ? static_cast<std::int64_t*>(dist_work.mutable_data()) : nullptr;
            slimcv::distance_transform_cdt_into(mask_ptr, shape, metric, dist_ptr, idx_ptr);
        } else {
            std::int32_t* dist_ptr = return_distances ? static_cast<std::int32_t*>(dist_work.mutable_data()) : nullptr;
            slimcv::distance_transform_cdt_into(mask_ptr, shape, metric, dist_ptr, idx_ptr);
        }
    }

    if (dist_copy_back) copy_to_user_out(dist_work, dist_user);
    if (idx_copy_back) copy_to_user_out(idx_work, idx_user);

    if (return_distances && return_indices) {
        return nb::make_tuple(dist_user, idx_user);
    }
    return return_distances ? nb::object(dist_user) : nb::object(idx_user);
}

nb::object signed_distance_transform_py(
    nb::handle input_obj,
    nb::handle sampling_obj,
    nb::handle dtype_obj) {
    auto mask_arr = b::as_c_array<bool>(b::as_array(input_obj));
    const auto shape = to_size_shape(mask_arr, "signed_distance_transform");
    const auto py_shape = to_py_shape(shape);
    const auto sampling = parse_sampling(sampling_obj, shape.size());

    bool use_f32 = false;
    if (!dtype_obj.is_none()) {
        auto np = nb::module_::import_("numpy");
        auto dt = nb::cast<b::dtype>(np.attr("dtype")(dtype_obj));
        if (dt.num() == NPY_FLOAT) {
            use_f32 = true;
        } else if (dt.num() != NPY_DOUBLE) {
            throw nb::type_error("signed_distance_transform dtype must be float32 or float64");
        }
    }

    const auto* mask_ptr = reinterpret_cast<const std::uint8_t*>(mask_arr.data());
    const auto numel = static_cast<std::size_t>(mask_arr.size());
    if (use_f32) {
        auto out = b::alloc_c_array<float>(py_shape);
        {
            b::optional_gil_release release(numel >= 4096);
            slimcv::signed_distance_transform_into(mask_ptr, shape, sampling, out.mutable_data());
        }
        return out;
    }
    auto out = b::alloc_c_array<double>(py_shape);
    {
        b::optional_gil_release release(numel >= 4096);
        slimcv::signed_distance_transform_into(mask_ptr, shape, sampling, out.mutable_data());
    }
    return out;
}

nb::object parabolic_morph_py(
    nb::handle image_obj,
    double scale,
    nb::handle sampling_obj,
    bool erosion) {
    auto raw = b::as_array(image_obj);
    if (raw.dtype().kind() == 'c') {
        throw nb::type_error("complex valued input is not supported");
    }
    const auto shape = to_size_shape(raw, erosion ? "parabolic_erosion" : "parabolic_dilation");
    const auto py_shape = to_py_shape(shape);
    const auto sampling = parse_sampling(sampling_obj, shape.size());
    const bool use_f32 = raw.dtype().kind() == 'f' && raw.itemsize() <= 4;

    if (use_f32) {
        auto in = b::as_c_array<float>(raw);
        auto out = b::alloc_c_array<float>(py_shape);
        const auto numel = static_cast<std::size_t>(in.size());
        {
            b::optional_gil_release release(numel >= 4096);
            slimcv::parabolic_envelope_nd_into(
                in.data(), out.mutable_data(), shape, sampling, erosion, scale);
        }
        return out;
    }
    auto in = b::as_c_array<double>(raw);
    auto out = b::alloc_c_array<double>(py_shape);
    const auto numel = static_cast<std::size_t>(in.size());
    {
        b::optional_gil_release release(numel >= 4096);
        slimcv::parabolic_envelope_nd_into(
            in.data(), out.mutable_data(), shape, sampling, erosion, scale);
    }
    return out;
}

} // namespace

void bind_api_morphology_ext(nb::module_& sub, std::vector<const char*>& names) {
    sub.def("distance_transform_edt", &distance_transform_edt_py,
            "input"_a, "sampling"_a = nb::none(),
            "return_distances"_a = true, "return_indices"_a = false,
            "distances"_a = nb::none(), "indices"_a = nb::none());
    sub.def("distance_transform_cdt", &distance_transform_cdt_py,
            "input"_a, "metric"_a = "cityblock",
            "return_distances"_a = true, "return_indices"_a = false,
            "distances"_a = nb::none(), "indices"_a = nb::none());
    sub.def("signed_distance_transform", &signed_distance_transform_py,
            "input"_a, "sampling"_a = nb::none(), "dtype"_a = nb::none());
    sub.def("parabolic_erosion",
            [](nb::handle image, double scale, nb::handle sampling) {
                return parabolic_morph_py(image, scale, sampling, true);
            },
            "image"_a, "scale"_a = 1.0, "sampling"_a = nb::none());
    sub.def("parabolic_dilation",
            [](nb::handle image, double scale, nb::handle sampling) {
                return parabolic_morph_py(image, scale, sampling, false);
            },
            "image"_a, "scale"_a = 1.0, "sampling"_a = nb::none());

    names.push_back("distance_transform_edt");
    names.push_back("distance_transform_cdt");
    names.push_back("signed_distance_transform");
    names.push_back("parabolic_erosion");
    names.push_back("parabolic_dilation");
}
