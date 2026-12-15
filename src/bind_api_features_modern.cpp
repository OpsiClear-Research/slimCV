#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"

#include "slimcv/agast.hpp"
#include "slimcv/akaze.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

slimcv::AgastType parse_agast_type(const std::string& type_name) {
    const std::string key = to_lower_ascii(type_name);
    if (key == "agast_5_8") return slimcv::AgastType::agast_5_8;
    if (key == "agast_7_12d") return slimcv::AgastType::agast_7_12d;
    if (key == "agast_7_12s") return slimcv::AgastType::agast_7_12s;
    if (key == "oast_9_16") return slimcv::AgastType::oast_9_16;
    throw nb::value_error(("unsupported AGAST type: '" + type_name + "'").c_str());
}

slimcv::AkazeDiffusivity parse_akaze_diffusivity(const std::string& diff_name) {
    const std::string key = to_lower_ascii(diff_name);
    if (key == "pm_g1") return slimcv::AkazeDiffusivity::pm_g1;
    if (key == "pm_g2") return slimcv::AkazeDiffusivity::pm_g2;
    if (key == "weickert") return slimcv::AkazeDiffusivity::weickert;
    if (key == "charbonnier") return slimcv::AkazeDiffusivity::charbonnier;
    throw nb::value_error(("unsupported AKAZE diffusivity: '" + diff_name + "'").c_str());
}

b::array prepare_grayscale_2d(nb::handle obj) {
    auto arr = b::as_array(obj);
    b::check_array_storage_with_buffers(arr);
    if (arr.ndim() != 2) {
        throw nb::value_error("image must be a 2-dimensional grayscale array");
    }
    if (arr.shape(0) <= 0 || arr.shape(1) <= 0) {
        throw nb::value_error("image cannot be empty");
    }
    const char kind = arr.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw nb::type_error("image must have a real numeric dtype");
    }
    if (!b::is_native_byteorder(arr.dtype())) {
        arr = nb::cast<b::array>(arr.attr("astype")(arr.dtype().attr("newbyteorder")("=")));
    }
    if (arr.dtype().num() == NPY_HALF) {
        arr = nb::cast<b::array>(arr.attr("astype")("float32"));
    }
    return b::prepare_aligned_c_array(arr, true, "unable to prepare contiguous 2D image");
}

nb::tuple pack_keypoints(const slimcv::CornerKeypointsResult& res) {
    const Py_ssize_t n = static_cast<Py_ssize_t>(res.count);
    auto kps = b::alloc_c_array<double>({n, Py_ssize_t{2}});
    auto resp = b::alloc_c_array<double>({n});
    if (n > 0) {
        std::memcpy(kps.mutable_data(), res.keypoints.data(),
                    res.keypoints.size() * sizeof(double));
        std::memcpy(resp.mutable_data(), res.responses.data(),
                    res.responses.size() * sizeof(double));
    }
    return nb::make_tuple(std::move(kps), std::move(resp));
}

template <typename Fn>
slimcv::CornerKeypointsResult run_corner_detector(const b::array& arr, Fn&& fn) {
    const std::size_t rows = static_cast<std::size_t>(arr.shape(0));
    const std::size_t cols = static_cast<std::size_t>(arr.shape(1));
    const auto ptype = b::pixel_type(arr.dtype());
    if (ptype == slimcv::PixelType::uint8 || ptype == slimcv::PixelType::float32 ||
        ptype == slimcv::PixelType::float64) {
        const void* ptr = arr.data();
        nb::gil_scoped_release release;
        return fn(ptr, rows, cols, ptype);
    }
    auto f64 = b::as_c_array<double>(arr);
    const void* ptr = f64.data();
    nb::gil_scoped_release release;
    return fn(ptr, rows, cols, slimcv::PixelType::float64);
}

nb::tuple fast_detect_py(
    nb::handle image, double threshold, bool nonmax_suppression, int n) {
    if (!std::isfinite(threshold) || threshold < 0.0) {
        throw nb::value_error("threshold must be finite and non-negative");
    }
    if (n < 1 || n > 16) {
        throw nb::value_error("n must be between 1 and 16");
    }
    auto arr = prepare_grayscale_2d(image);
    auto res = run_corner_detector(arr, [&](const void* ptr, std::size_t rows,
                                            std::size_t cols, slimcv::PixelType pt) {
        return slimcv::fast_detect(ptr, rows, cols, pt, threshold, nonmax_suppression, n);
    });
    return pack_keypoints(res);
}

nb::tuple agast_detect_py(
    nb::handle image, double threshold, bool nonmax_suppression, const std::string& type) {
    if (!std::isfinite(threshold) || threshold < 0.0) {
        throw nb::value_error("threshold must be finite and non-negative");
    }
    const slimcv::AgastType kind = parse_agast_type(type);
    auto arr = prepare_grayscale_2d(image);
    auto res = run_corner_detector(arr, [&](const void* ptr, std::size_t rows,
                                            std::size_t cols, slimcv::PixelType pt) {
        return slimcv::agast_detect(ptr, rows, cols, pt, threshold, nonmax_suppression, kind);
    });
    return pack_keypoints(res);
}

nb::tuple akaze_detect_and_compute_py(
    nb::handle image, double threshold, int n_octaves, int n_sublevels,
    const std::string& diffusivity, int descriptor_size, int descriptor_channels) {
    if (!std::isfinite(threshold) || threshold < 0.0) {
        throw nb::value_error("threshold must be finite and non-negative");
    }
    if (n_octaves < 1 || n_octaves > 16) {
        throw nb::value_error("n_octaves must be between 1 and 16");
    }
    if (n_sublevels < 1 || n_sublevels > 16) {
        throw nb::value_error("n_sublevels must be between 1 and 16");
    }
    if (descriptor_channels < 1 || descriptor_channels > 3) {
        throw nb::value_error("descriptor_channels must be 1, 2, or 3");
    }
    const int max_bits = 162 * descriptor_channels;
    if (descriptor_size < 0 || descriptor_size > max_bits) {
        throw nb::value_error("descriptor_size out of valid range");
    }

    slimcv::AkazeOptions opts;
    opts.threshold = threshold;
    opts.n_octaves = n_octaves;
    opts.n_sublevels = n_sublevels;
    opts.diffusivity = parse_akaze_diffusivity(diffusivity);
    opts.descriptor_size = descriptor_size;
    opts.descriptor_channels = descriptor_channels;

    auto arr = prepare_grayscale_2d(image);
    const std::size_t rows = static_cast<std::size_t>(arr.shape(0));
    const std::size_t cols = static_cast<std::size_t>(arr.shape(1));
    const auto ptype = b::pixel_type(arr.dtype());

    slimcv::AkazeResult res;
    {
        const void* ptr = arr.data();
        nb::gil_scoped_release release;
        res = slimcv::akaze_detect_and_compute(ptr, rows, cols, ptype, opts);
    }

    const Py_ssize_t n = static_cast<Py_ssize_t>(res.count);
    const Py_ssize_t d = static_cast<Py_ssize_t>(res.descriptor_bytes);
    auto kps = b::alloc_c_array<double>({n, Py_ssize_t{2}});
    auto scales = b::alloc_c_array<double>({n});
    auto angles = b::alloc_c_array<double>({n});
    auto responses = b::alloc_c_array<double>({n});
    auto descriptors = b::alloc_c_array<std::uint8_t>({n, d});

    if (n > 0) {
        std::memcpy(kps.mutable_data(), res.keypoints.data(),
                    res.keypoints.size() * sizeof(double));
        std::memcpy(scales.mutable_data(), res.scales.data(),
                    res.scales.size() * sizeof(double));
        std::memcpy(angles.mutable_data(), res.angles.data(),
                    res.angles.size() * sizeof(double));
        std::memcpy(responses.mutable_data(), res.responses.data(),
                    res.responses.size() * sizeof(double));
        if (d > 0) {
            std::memcpy(descriptors.mutable_data(), res.descriptors.data(),
                        res.descriptors.size() * sizeof(std::uint8_t));
        }
    }

    return nb::make_tuple(
        std::move(kps), std::move(scales), std::move(angles),
        std::move(responses), std::move(descriptors));
}

}  // namespace

void bind_features_modern(nanobind::module_& sub, nanobind::list& names) {
    sub.def("fast_detect", &fast_detect_py,
            "image"_a, "threshold"_a = 10.0, "nonmax_suppression"_a = true, "n"_a = 9);
    names.append("fast_detect");

    sub.def("agast_detect", &agast_detect_py,
            "image"_a, "threshold"_a = 10.0, "nonmax_suppression"_a = true,
            "type"_a = "agast_7_12d");
    names.append("agast_detect");

    sub.def("akaze_detect_and_compute", &akaze_detect_and_compute_py,
            "image"_a, nb::kw_only(),
            "threshold"_a = 0.001, "n_octaves"_a = 4, "n_sublevels"_a = 4,
            "diffusivity"_a = "pm_g2", "descriptor_size"_a = 0, "descriptor_channels"_a = 3);
    names.append("akaze_detect_and_compute");
}
