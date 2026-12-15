#include "bind_api_common.hpp"
#include "slimcv/usac.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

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

slimcv::UsacScore parse_usac_method(const std::string& method) {
    const std::string key = to_lower_ascii(method);
    if (key == "magsac++" || key == "magsac_pp" || key == "magsac") {
        return slimcv::UsacScore::magsac_pp;
    }
    if (key == "msac") {
        return slimcv::UsacScore::msac;
    }
    if (key == "ransac") {
        return slimcv::UsacScore::ransac;
    }
    throw nb::value_error(("unsupported USAC method: '" + method + "'").c_str());
}

slimcv::UsacSampler parse_usac_sampler(const std::string& sampler) {
    const std::string key = to_lower_ascii(sampler);
    if (key == "prosac") {
        return slimcv::UsacSampler::prosac;
    }
    if (key == "uniform") {
        return slimcv::UsacSampler::uniform;
    }
    if (key == "napsac") {
        return slimcv::UsacSampler::napsac;
    }
    throw nb::value_error(("unsupported USAC sampler: '" + sampler + "'").c_str());
}

slimcv::UsacOptions make_usac_options(double threshold, double confidence, std::size_t max_iterations,
                                      const std::string& method, const std::string& sampler,
                                      std::uint64_t seed) {
    if (!std::isfinite(threshold) || threshold <= 0.0) {
        throw nb::value_error("threshold must be a finite positive number");
    }
    if (!std::isfinite(confidence) || confidence <= 0.0 || confidence >= 1.0) {
        throw nb::value_error("confidence must be strictly between 0 and 1");
    }
    if (max_iterations == 0) {
        throw nb::value_error("max_iterations must be at least 1");
    }
    slimcv::UsacOptions opt;
    opt.threshold = threshold;
    opt.confidence = confidence;
    opt.max_iterations = max_iterations;
    opt.score = parse_usac_method(method);
    opt.sampler = parse_usac_sampler(sampler);
    opt.seed = seed;
    return opt;
}

b::array_t<double, b::array::c_style> prepare_points_2d(nb::handle obj, Py_ssize_t cols, const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() != 2 || arr.shape(1) != cols) {
        throw nb::value_error((std::string(name) + " must have shape (N, " + std::to_string(cols) + ")").c_str());
    }
    return arr;
}

nb::tuple pack_usac_result(const slimcv::UsacResult& res, Py_ssize_t n,
                           const std::vector<Py_ssize_t>& model_shape,
                           std::size_t expected_model_size) {
    auto model_arr = b::alloc_c_array<double>(model_shape);
    double* m_ptr = model_arr.mutable_data();
    if (res.success && res.model.size() == expected_model_size) {
        std::copy(res.model.begin(), res.model.end(), m_ptr);
    } else {
        std::fill_n(m_ptr, expected_model_size, std::numeric_limits<double>::quiet_NaN());
    }

    auto mask_arr = b::alloc_c_array<bool>({n});
    bool* mask_ptr = mask_arr.mutable_data();
    if (res.success && res.inliers.size() == static_cast<std::size_t>(n)) {
        for (Py_ssize_t i = 0; i < n; ++i) {
            mask_ptr[i] = (res.inliers[static_cast<std::size_t>(i)] != 0);
        }
    } else {
        std::fill_n(mask_ptr, static_cast<std::size_t>(n), false);
    }

    return nb::make_tuple(std::move(model_arr), std::move(mask_arr));
}

template <typename EstimatorFn>
nb::tuple run_pairwise_2d(nb::handle src_obj, nb::handle dst_obj, double threshold, double confidence,
                          std::size_t max_iterations, const std::string& method,
                          const std::string& sampler, std::uint64_t seed, EstimatorFn fn) {
    const auto opt = make_usac_options(threshold, confidence, max_iterations, method, sampler, seed);
    auto src = prepare_points_2d(src_obj, 2, "src");
    auto dst = prepare_points_2d(dst_obj, 2, "dst");
    if (src.shape(0) != dst.shape(0)) {
        throw nb::value_error("src and dst must have the same number of points");
    }
    const Py_ssize_t n = src.shape(0);
    const double* src_ptr = src.data();
    const double* dst_ptr = dst.data();

    slimcv::UsacResult res;
    {
        nb::gil_scoped_release release;
        res = fn(src_ptr, dst_ptr, static_cast<std::size_t>(n), opt);
    }
    return pack_usac_result(res, n, {3, 3}, 9);
}

nb::tuple usac_homography_py(nb::handle src, nb::handle dst, double threshold, double confidence,
                             std::size_t max_iterations, const std::string& method,
                             const std::string& sampler, std::uint64_t seed) {
    return run_pairwise_2d(src, dst, threshold, confidence, max_iterations, method, sampler, seed,
                           &slimcv::usac_homography);
}

nb::tuple usac_fundamental_py(nb::handle src, nb::handle dst, double threshold, double confidence,
                              std::size_t max_iterations, const std::string& method,
                              const std::string& sampler, std::uint64_t seed) {
    return run_pairwise_2d(src, dst, threshold, confidence, max_iterations, method, sampler, seed,
                           &slimcv::usac_fundamental);
}

nb::tuple usac_essential_py(nb::handle pts1, nb::handle pts2, double threshold, double confidence,
                            std::size_t max_iterations, const std::string& method,
                            const std::string& sampler, std::uint64_t seed) {
    return run_pairwise_2d(pts1, pts2, threshold, confidence, max_iterations, method, sampler, seed,
                           &slimcv::usac_essential);
}

nb::tuple usac_affine_py(nb::handle src, nb::handle dst, double threshold, double confidence,
                         std::size_t max_iterations, const std::string& method,
                         const std::string& sampler, std::uint64_t seed) {
    return run_pairwise_2d(src, dst, threshold, confidence, max_iterations, method, sampler, seed,
                           &slimcv::usac_affine2d);
}

nb::tuple usac_plane_py(nb::handle pts_obj, double threshold, double confidence,
                        std::size_t max_iterations, const std::string& method,
                        const std::string& sampler, std::uint64_t seed) {
    const auto opt = make_usac_options(threshold, confidence, max_iterations, method, sampler, seed);
    auto pts = prepare_points_2d(pts_obj, 3, "pts");
    const Py_ssize_t n = pts.shape(0);
    const double* pts_ptr = pts.data();

    slimcv::UsacResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::usac_plane3d(pts_ptr, static_cast<std::size_t>(n), opt);
    }
    return pack_usac_result(res, n, {4}, 4);
}

nb::tuple usac_line_py(nb::handle pts_obj, double threshold, double confidence,
                       std::size_t max_iterations, const std::string& method,
                       const std::string& sampler, std::uint64_t seed) {
    const auto opt = make_usac_options(threshold, confidence, max_iterations, method, sampler, seed);
    auto pts = prepare_points_2d(pts_obj, 2, "pts");
    const Py_ssize_t n = pts.shape(0);
    const double* pts_ptr = pts.data();

    slimcv::UsacResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::usac_line2d(pts_ptr, static_cast<std::size_t>(n), opt);
    }
    return pack_usac_result(res, n, {3}, 3);
}

}  // namespace

void bind_usac_measure(nanobind::module_& sub, nanobind::list& names) {
    sub.def("usac_homography", &usac_homography_py,
            "src"_a, "dst"_a, "threshold"_a = 3.0, "confidence"_a = 0.99,
            "max_iterations"_a = 5000, "method"_a = "magsac++",
            "sampler"_a = "prosac", "seed"_a = 42);
    names.append("usac_homography");

    sub.def("usac_fundamental", &usac_fundamental_py,
            "src"_a, "dst"_a, "threshold"_a = 3.0, "confidence"_a = 0.99,
            "max_iterations"_a = 5000, "method"_a = "magsac++",
            "sampler"_a = "prosac", "seed"_a = 42);
    names.append("usac_fundamental");

    sub.def("usac_essential", &usac_essential_py,
            "pts1"_a, "pts2"_a, "threshold"_a = 3.0, "confidence"_a = 0.99,
            "max_iterations"_a = 5000, "method"_a = "magsac++",
            "sampler"_a = "prosac", "seed"_a = 42);
    names.append("usac_essential");

    sub.def("usac_affine", &usac_affine_py,
            "src"_a, "dst"_a, "threshold"_a = 3.0, "confidence"_a = 0.99,
            "max_iterations"_a = 5000, "method"_a = "magsac++",
            "sampler"_a = "prosac", "seed"_a = 42);
    names.append("usac_affine");

    sub.def("usac_plane", &usac_plane_py,
            "pts"_a, "threshold"_a = 3.0, "confidence"_a = 0.99,
            "max_iterations"_a = 5000, "method"_a = "magsac++",
            "sampler"_a = "prosac", "seed"_a = 42);
    names.append("usac_plane");

    sub.def("usac_line", &usac_line_py,
            "pts"_a, "threshold"_a = 3.0, "confidence"_a = 0.99,
            "max_iterations"_a = 5000, "method"_a = "magsac++",
            "sampler"_a = "prosac", "seed"_a = 42);
    names.append("usac_line");
}
