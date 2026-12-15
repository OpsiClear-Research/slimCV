#include "bind_api_common.hpp"
#include "slimcv/contours_snic.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

slimcv::ContourMode parse_contour_mode(const std::string& mode) {
    if (mode == "external") return slimcv::ContourMode::external;
    if (mode == "list") return slimcv::ContourMode::list;
    if (mode == "ccomp") return slimcv::ContourMode::ccomp;
    if (mode == "tree") return slimcv::ContourMode::tree;
    throw nb::value_error(("unsupported contour mode: '" + mode +
                           "' (expected 'external', 'list', 'ccomp', or 'tree')").c_str());
}

slimcv::ContourMethod parse_contour_method(const std::string& method) {
    if (method == "none") return slimcv::ContourMethod::none;
    if (method == "simple") return slimcv::ContourMethod::simple;
    throw nb::value_error(("unsupported contour method: '" + method +
                           "' (expected 'none' or 'simple')").c_str());
}

template<class T>
void pack_nonzero_u8(const T* src, std::size_t n, std::vector<std::uint8_t>& dst) {
    dst.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = (src[i] != T(0)) ? std::uint8_t{1} : std::uint8_t{0};
    }
}

nb::tuple find_contours_hierarchy_py(
    nb::handle image_obj,
    const std::string& mode_str,
    const std::string& method_str) {
    const auto mode = parse_contour_mode(mode_str);
    const auto method = parse_contour_method(method_str);

    auto arr = b::as_array(image_obj);
    if (arr.ndim() != 2) {
        throw nb::value_error("image must be a 2D array");
    }
    b::check_array_storage_with_buffers(arr);

    const Py_ssize_t rows = arr.shape(0);
    const Py_ssize_t cols = arr.shape(1);
    if (rows < 0 || cols < 0) {
        throw nb::value_error("image dimensions must be non-negative");
    }

    const std::size_t ur = static_cast<std::size_t>(rows);
    const std::size_t uc = static_cast<std::size_t>(cols);
    const std::size_t n = ur * uc;

    std::vector<std::uint8_t> binary_owned;
    const std::uint8_t* binary_ptr = nullptr;

    if (n > 0) {
        const int dt = arr.dtype().num();
        if ((dt == NPY_BOOL || dt == NPY_UINT8) && b::is_aligned_c(arr) && b::is_native_byteorder(arr.dtype())) {
            binary_ptr = static_cast<const std::uint8_t*>(arr.data());
        } else if (dt == NPY_BOOL || dt == NPY_UINT8) {
            auto c_arr = b::as_c_array<std::uint8_t>(arr);
            binary_owned.assign(c_arr.data(), c_arr.data() + n);
            binary_ptr = binary_owned.data();
        } else if (dt == NPY_INT32) {
            auto c_arr = b::as_c_array<std::int32_t>(arr);
            pack_nonzero_u8(c_arr.data(), n, binary_owned);
            binary_ptr = binary_owned.data();
        } else if (dt == NPY_INT64) {
            auto c_arr = b::as_c_array<std::int64_t>(arr);
            pack_nonzero_u8(c_arr.data(), n, binary_owned);
            binary_ptr = binary_owned.data();
        } else if (dt == NPY_FLOAT) {
            auto c_arr = b::as_c_array<float>(arr);
            pack_nonzero_u8(c_arr.data(), n, binary_owned);
            binary_ptr = binary_owned.data();
        } else {
            auto c_arr = b::as_c_array<double>(arr);
            pack_nonzero_u8(c_arr.data(), n, binary_owned);
            binary_ptr = binary_owned.data();
        }
    }

    slimcv::ContourHierarchyResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::find_contours_hierarchy(binary_ptr, ur, uc, mode, method);
    }

    nb::list py_contours;
    for (const auto& c : res.contours) {
        const Py_ssize_t pts = static_cast<Py_ssize_t>(c.size() / 2);
        auto c_arr = b::alloc_c_array<std::int32_t>({pts, 2});
        if (pts > 0) {
            std::memcpy(c_arr.mutable_data(), c.data(), c.size() * sizeof(std::int32_t));
        }
        py_contours.append(std::move(c_arr));
    }

    const Py_ssize_t k = static_cast<Py_ssize_t>(res.contours.size());
    auto py_hierarchy = b::alloc_c_array<std::int32_t>({k, 4});
    if (k > 0) {
        std::memcpy(py_hierarchy.mutable_data(), res.hierarchy.data(),
                    res.hierarchy.size() * sizeof(std::int32_t));
    }

    return nb::make_tuple(std::move(py_contours), std::move(py_hierarchy));
}

nb::object snic_py(
    nb::handle image_obj,
    Py_ssize_t n_segments,
    double compactness,
    nb::handle spacing_obj,
    nb::handle convert2lab_obj,
    nb::handle mask_obj,
    Py_ssize_t start_label) {
    if (n_segments <= 0) {
        throw nb::value_error("n_segments must be a positive integer");
    }
    if (!std::isfinite(compactness) || compactness <= 0.0) {
        throw nb::value_error("compactness must be finite and positive");
    }
    if (start_label != 0 && start_label != 1) {
        throw nb::value_error("start_label should be 0 or 1");
    }

    auto img = b::as_array(image_obj);
    b::check_array_storage_with_buffers(img);
    const Py_ssize_t ndim = img.ndim();
    if (ndim < 2 || ndim > 4) {
        throw nb::value_error("snic requires a 2D or 3D image (with optional channel axis)");
    }
    for (Py_ssize_t d = 0; d < ndim; ++d) {
        if (img.shape(d) <= 0) {
            throw nb::value_error("snic image dimensions must be positive");
        }
    }

    std::vector<double> spacing_vals;
    if (!spacing_obj.is_none()) {
        spacing_vals = nb::cast<std::vector<double>>(spacing_obj);
    }

    b::array_t<bool, b::array::c_style> mask_arr;
    bool has_mask = !mask_obj.is_none();
    if (has_mask) {
        mask_arr = b::as_c_array<bool>(mask_obj);
    }

    int rank = 2;
    std::size_t channels = 1;
    if (ndim == 2) {
        rank = 2;
        channels = 1;
    } else if (ndim == 3) {
        if (convert2lab_obj.is(nb::bool_(true))) {
            rank = 2;
            channels = static_cast<std::size_t>(img.shape(2));
        } else if (has_mask && mask_arr.ndim() == 3) {
            rank = 3;
            channels = 1;
        } else if (has_mask && mask_arr.ndim() == 2) {
            rank = 2;
            channels = static_cast<std::size_t>(img.shape(2));
        } else if (!spacing_obj.is_none() && spacing_vals.size() == 3) {
            rank = 3;
            channels = 1;
        } else if (!spacing_obj.is_none() && spacing_vals.size() == 2) {
            rank = 2;
            channels = static_cast<std::size_t>(img.shape(2));
        } else if (img.shape(2) <= 4) {
            rank = 2;
            channels = static_cast<std::size_t>(img.shape(2));
        } else {
            rank = 3;
            channels = 1;
        }
    } else {
        rank = 3;
        channels = static_cast<std::size_t>(img.shape(3));
    }

    std::vector<Py_ssize_t> spatial_py(static_cast<std::size_t>(rank));
    std::array<std::size_t, 3> spatial_extents{};
    for (int d = 0; d < rank; ++d) {
        spatial_py[static_cast<std::size_t>(d)] = img.shape(d);
        spatial_extents[static_cast<std::size_t>(d)] = static_cast<std::size_t>(img.shape(d));
    }

    bool use_lab = false;
    if (convert2lab_obj.is(nb::bool_(true))) {
        if (channels != 3) {
            throw nb::value_error("Lab colorspace conversion requires an RGB image (3 channels)");
        }
        use_lab = true;
    } else if (convert2lab_obj.is_none()) {
        use_lab = (channels == 3);
    } else if (!convert2lab_obj.is(nb::bool_(false))) {
        throw nb::type_error("convert2lab must be a bool or None");
    }

    slimcv::SnicOptions opt;
    opt.n_segments = static_cast<std::size_t>(n_segments);
    opt.compactness = compactness;
    opt.start_label = static_cast<std::ptrdiff_t>(start_label);
    opt.convert2lab = use_lab;

    if (!spacing_obj.is_none()) {
        if (spacing_vals.size() != static_cast<std::size_t>(rank)) {
            throw nb::value_error("spacing must have one value per spatial dimension");
        }
        for (int d = 0; d < rank; ++d) {
            const double s = spacing_vals[static_cast<std::size_t>(d)];
            if (!std::isfinite(s) || s <= 0.0) {
                throw nb::value_error("spacing values must be finite and positive");
            }
            opt.spacing[static_cast<std::size_t>(d)] = s;
        }
    }

    const std::uint8_t* mask_ptr = nullptr;
    if (has_mask) {
        if (mask_arr.ndim() != rank || !b::shapes_equal(mask_arr, spatial_py.data(), rank)) {
            throw nb::value_error("image and mask should have the same spatial shape");
        }
        mask_ptr = reinterpret_cast<const std::uint8_t*>(mask_arr.data());
        bool any_true = false;
        for (Py_ssize_t i = 0; i < mask_arr.size(); ++i) {
            if (mask_ptr[i]) {
                any_true = true;
                break;
            }
        }
        if (!any_true) {
            throw nb::value_error("mask must contain at least one True pixel");
        }
    }

    auto out_arr = b::alloc_c_array<Py_ssize_t>(spatial_py);
    auto* out_ptr = out_arr.mutable_data();
    const std::size_t out_size = static_cast<std::size_t>(out_arr.size());
    const std::span<const std::size_t> sp_span(spatial_extents.data(), static_cast<std::size_t>(rank));

    const int dt = img.dtype().num();
    bool ok = false;
    if (dt == NPY_UINT8 && b::is_aligned_c(img) && b::is_native_byteorder(img.dtype())) {
        const auto* ptr = static_cast<const std::uint8_t*>(img.data());
        const std::size_t sz = static_cast<std::size_t>(img.size());
        nb::gil_scoped_release release;
        ok = slimcv::snic_into(ptr, sz, sp_span, channels, opt, mask_ptr, out_ptr, out_size);
    } else if (dt == NPY_FLOAT && b::is_aligned_c(img) && b::is_native_byteorder(img.dtype())) {
        const auto* ptr = static_cast<const float*>(img.data());
        const std::size_t sz = static_cast<std::size_t>(img.size());
        nb::gil_scoped_release release;
        ok = slimcv::snic_into(ptr, sz, sp_span, channels, opt, mask_ptr, out_ptr, out_size);
    } else {
        auto c_arr = b::as_c_array<double>(img);
        const auto* ptr = c_arr.data();
        const std::size_t sz = static_cast<std::size_t>(c_arr.size());
        nb::gil_scoped_release release;
        ok = slimcv::snic_into(ptr, sz, sp_span, channels, opt, mask_ptr, out_ptr, out_size);
    }

    if (!ok) {
        throw nb::value_error("unmasked NaN or infinite values or invalid SNIC parameters");
    }
    return out_arr;
}

}  // namespace

void bind_contours_measure(nanobind::module_& sub, nanobind::list& names) {
    sub.def("find_contours_hierarchy", &find_contours_hierarchy_py,
            "image"_a, "mode"_a = "tree", "method"_a = "simple");
    names.append("find_contours_hierarchy");
}

void bind_snic_segmentation(nanobind::module_& sub, nanobind::list& names) {
    sub.def("snic", &snic_py,
            "image"_a, "n_segments"_a = 100, "compactness"_a = 10.0,
            nb::kw_only(), "spacing"_a = nb::none(), "convert2lab"_a = nb::none(),
            "mask"_a = nb::none(), "start_label"_a = 1);
    names.append("snic");
}
