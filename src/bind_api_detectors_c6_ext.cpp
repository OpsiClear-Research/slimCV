#include "bind_api_common.hpp"
#include "slimcv/vision_detectors_c6.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b = nanobind;
namespace sb = slimcv::bindings;
using namespace b::literals;

namespace {

struct GrayImage2D {
    std::vector<double> data;
    std::size_t height = 0;
    std::size_t width = 0;
};

struct ColorImage2D {
    std::vector<double> data;
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 1;
    bool is_unit_float = false;
};

ColorImage2D prepare_image_255(b::handle obj, const char* fn_name, bool allow_color) {
    auto arr = sb::as_array(obj);
    sb::check_array_storage_with_buffers(arr);
    const char kind = arr.dtype().kind();
    if (!std::strchr("biuf", kind) || arr.dtype().itemsize() > 8) {
        throw b::type_error((std::string(fn_name) + ": image must have real numeric or bool dtype").c_str());
    }
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw b::value_error((std::string(fn_name) + ": image must be 2D (H, W) or 3D (H, W, 3|4)").c_str());
    }
    const Py_ssize_t h_py = arr.shape(0);
    const Py_ssize_t w_py = arr.shape(1);
    if (h_py <= 0 || w_py <= 0) {
        throw b::value_error((std::string(fn_name) + ": image dimensions must be positive").c_str());
    }
    const std::size_t h = static_cast<std::size_t>(h_py);
    const std::size_t w = static_cast<std::size_t>(w_py);
    const std::size_t hw = h * w;
    const int num = arr.dtype().num();

    auto f64 = sb::as_c_array<double>(arr);
    const double* src = f64.data();
    const std::size_t total = static_cast<std::size_t>(f64.size());

    double scale = 1.0;
    bool unit_float = false;
    if (num == NPY_BOOL) {
        scale = 255.0;
    } else if (num == NPY_USHORT) {
        scale = 255.0 / 65535.0;
    } else if (kind == 'f' && total > 0) {
        double min_v = src[0], max_v = src[0];
        for (std::size_t i = 1; i < total; ++i) {
            if (std::isfinite(src[i])) {
                min_v = std::min(min_v, src[i]);
                max_v = std::max(max_v, src[i]);
            }
        }
        if (min_v >= 0.0 && max_v <= 1.0 && max_v > 0.0) {
            scale = 255.0;
            unit_float = true;
        }
    }

    ColorImage2D out;
    out.height = h;
    out.width = w;
    out.is_unit_float = unit_float;

    if (arr.ndim() == 2) {
        out.channels = 1;
        out.data.resize(hw);
        for (std::size_t i = 0; i < hw; ++i) {
            out.data[i] = src[i] * scale;
        }
        return out;
    }

    const Py_ssize_t c_py = arr.shape(2);
    if (c_py != 1 && c_py != 3 && c_py != 4) {
        throw b::value_error((std::string(fn_name) + ": 3D image must have 1, 3 (RGB), or 4 (RGBA) channels").c_str());
    }
    const std::size_t c = static_cast<std::size_t>(c_py);

    if (allow_color && (c == 3 || c == 4)) {
        out.channels = 3;
        out.data.resize(hw * 3);
        for (std::size_t i = 0; i < hw; ++i) {
            const double* px = src + i * c;
            out.data[3 * i + 0] = px[0] * scale;
            out.data[3 * i + 1] = px[1] * scale;
            out.data[3 * i + 2] = px[2] * scale;
        }
        return out;
    }

    out.channels = 1;
    out.data.resize(hw);
    if (c == 1) {
        for (std::size_t i = 0; i < hw; ++i) {
            out.data[i] = src[i] * scale;
        }
    } else {
        for (std::size_t i = 0; i < hw; ++i) {
            const double* px = src + i * c;
            out.data[i] = (0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2]) * scale;
        }
    }
    return out;
}

GrayImage2D prepare_gray_image(b::handle obj, const char* fn_name) {
    ColorImage2D img = prepare_image_255(obj, fn_name, false);
    return GrayImage2D{std::move(img.data), img.height, img.width};
}

GrayImage2D prepare_edge_map(b::handle obj, const char* fn_name, const char* arg_name) {
    auto arr = sb::as_array(obj);
    sb::check_array_storage_with_buffers(arr);
    const char kind = arr.dtype().kind();
    if (!std::strchr("biuf", kind) || arr.dtype().itemsize() > 8) {
        throw b::type_error((std::string(fn_name) + ": " + arg_name + " must have real numeric or bool dtype").c_str());
    }
    if (arr.ndim() != 2) {
        throw b::value_error((std::string(fn_name) + ": " + arg_name + " must be a 2D array (H, W)").c_str());
    }
    const Py_ssize_t h_py = arr.shape(0);
    const Py_ssize_t w_py = arr.shape(1);
    if (h_py <= 0 || w_py <= 0) {
        throw b::value_error((std::string(fn_name) + ": " + arg_name + " dimensions must be positive").c_str());
    }
    auto f64 = sb::as_c_array<double>(arr);
    GrayImage2D out;
    out.height = static_cast<std::size_t>(h_py);
    out.width = static_cast<std::size_t>(w_py);
    out.data.assign(f64.data(), f64.data() + f64.size());
    return out;
}

b::tuple stereo_patchmatch_py(
    b::handle left_obj,
    b::handle right_obj,
    int max_disparity,
    int patch_radius,
    int iterations,
    double gamma,
    double alpha,
    double tau_col,
    double tau_grad) {

    ColorImage2D left = prepare_image_255(left_obj, "stereo_patchmatch", true);
    ColorImage2D right = prepare_image_255(right_obj, "stereo_patchmatch", true);
    if (left.height != right.height || left.width != right.width) {
        throw b::value_error("stereo_patchmatch: left and right images must have identical (H, W)");
    }
    if (left.channels != right.channels) {
        // Unify to 1-channel grayscale if one view is gray and the other is RGB
        auto to_gray = [](ColorImage2D& im) {
            if (im.channels == 1) return;
            const std::size_t hw = im.height * im.width;
            std::vector<double> g(hw);
            for (std::size_t i = 0; i < hw; ++i) {
                const double* px = im.data.data() + 3 * i;
                g[i] = 0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2];
            }
            im.data = std::move(g);
            im.channels = 1;
        };
        to_gray(left);
        to_gray(right);
    }

    slimcv::StereoPatchMatchOptions opt;
    opt.max_disparity = max_disparity;
    opt.patch_radius = patch_radius;
    opt.iterations = iterations;
    opt.gamma = gamma;
    opt.alpha = alpha;
    opt.tau_col = tau_col;
    opt.tau_grad = tau_grad;

    slimcv::StereoPatchMatchResult res;
    {
        b::gil_scoped_release release;
        res = slimcv::stereo_patchmatch(
            left.data.data(), right.data.data(),
            left.height, left.width, left.channels, opt);
    }

    const Py_ssize_t h = static_cast<Py_ssize_t>(res.height);
    const Py_ssize_t w = static_cast<Py_ssize_t>(res.width);
    auto disp_arr = sb::alloc_c_array<double>({h, w});
    auto norm_arr = sb::alloc_c_array<double>({h, w, 3});
    std::copy(res.disparity.begin(), res.disparity.end(), disp_arr.mutable_data());
    std::copy(res.normals.begin(), res.normals.end(), norm_arr.mutable_data());
    return b::make_tuple(std::move(disp_arr), std::move(norm_arr));
}

sb::array_t<double> compute_lbd_py(
    b::handle image_obj,
    b::handle lines_obj,
    int n_bands,
    int band_width) {

    GrayImage2D img = prepare_gray_image(image_obj, "compute_lbd");
    auto lines = sb::as_c_array<double>(lines_obj);
    if (lines.ndim() != 2 || lines.shape(1) != 4) {
        throw b::value_error("compute_lbd: lines must have shape (L, 4) as [y1, x1, y2, x2]");
    }
    if (n_bands < 1 || band_width < 1) {
        throw b::value_error("compute_lbd: n_bands and band_width must be >= 1");
    }
    const std::size_t n_lines = static_cast<std::size_t>(lines.shape(0));
    const double* lines_ptr = (n_lines > 0) ? lines.data() : nullptr;

    std::vector<double> desc;
    {
        b::gil_scoped_release release;
        desc = slimcv::compute_lbd(
            img.data.data(), img.height, img.width,
            lines_ptr, n_lines, n_bands, band_width);
    }

    const Py_ssize_t rows = static_cast<Py_ssize_t>(n_lines);
    const Py_ssize_t cols = static_cast<Py_ssize_t>(n_bands) * 8;
    auto out = sb::alloc_c_array<double>({rows, cols});
    if (!desc.empty()) {
        std::copy(desc.begin(), desc.end(), out.mutable_data());
    }
    return out;
}

b::tuple match_lbd_py(
    b::handle desc1_obj,
    b::handle desc2_obj,
    double ratio_thresh) {

    auto d1 = sb::as_c_array<double>(desc1_obj);
    auto d2 = sb::as_c_array<double>(desc2_obj);
    if (d1.ndim() != 2 || d2.ndim() != 2) {
        throw b::value_error("match_lbd: desc1 and desc2 must be 2D arrays");
    }
    if (d1.shape(1) != d2.shape(1) || d1.shape(1) <= 0) {
        throw b::value_error("match_lbd: desc1 and desc2 must have identical positive descriptor dimension");
    }
    const std::size_t n1 = static_cast<std::size_t>(d1.shape(0));
    const std::size_t n2 = static_cast<std::size_t>(d2.shape(0));
    const std::size_t dim = static_cast<std::size_t>(d1.shape(1));
    const double* p1 = (n1 > 0) ? d1.data() : nullptr;
    const double* p2 = (n2 > 0) ? d2.data() : nullptr;

    slimcv::LbdMatchResult res;
    {
        b::gil_scoped_release release;
        res = slimcv::match_lbd(p1, n1, p2, n2, dim, ratio_thresh);
    }

    const Py_ssize_t m = static_cast<Py_ssize_t>(res.distances.size());
    auto m_arr = sb::alloc_c_array<std::int64_t>({m, 2});
    auto d_arr = sb::alloc_c_array<double>({m});
    if (m > 0) {
        std::copy(res.matches.begin(), res.matches.end(), m_arr.mutable_data());
        std::copy(res.distances.begin(), res.distances.end(), d_arr.mutable_data());
    }
    return b::make_tuple(std::move(m_arr), std::move(d_arr));
}

b::tuple phase_congruency_py(
    b::handle image_obj,
    int n_scale,
    int n_orient,
    double min_wave_length,
    double mult,
    double sigma_onf,
    double k) {

    GrayImage2D img = prepare_gray_image(image_obj, "phase_congruency");
    slimcv::PhaseCongruencyOptions opt;
    opt.n_scale = n_scale;
    opt.n_orient = n_orient;
    opt.min_wave_length = min_wave_length;
    opt.mult = mult;
    opt.sigma_onf = sigma_onf;
    opt.k = k;

    slimcv::PhaseCongruencyResult res;
    {
        b::gil_scoped_release release;
        res = slimcv::phase_congruency(img.data.data(), img.height, img.width, opt);
    }

    const Py_ssize_t h = static_cast<Py_ssize_t>(res.height);
    const Py_ssize_t w = static_cast<Py_ssize_t>(res.width);
    auto pc_arr = sb::alloc_c_array<double>({h, w});
    auto or_arr = sb::alloc_c_array<double>({h, w});
    auto ft_arr = sb::alloc_c_array<double>({h, w});
    std::copy(res.pc.begin(), res.pc.end(), pc_arr.mutable_data());
    std::copy(res.orientation.begin(), res.orientation.end(), or_arr.mutable_data());
    std::copy(res.feature_type.begin(), res.feature_type.end(), ft_arr.mutable_data());
    return b::make_tuple(std::move(pc_arr), std::move(or_arr), std::move(ft_arr));
}

b::tuple hough_generalized_py(
    b::handle image_edges_obj,
    b::handle template_edges_obj,
    double angle_step,
    double scale_min,
    double scale_max,
    double scale_step,
    double threshold) {

    GrayImage2D img = prepare_edge_map(image_edges_obj, "hough_generalized", "image_edges");
    GrayImage2D tpl = prepare_edge_map(template_edges_obj, "hough_generalized", "template_edges");

    slimcv::GeneralizedHoughOptions opt;
    opt.angle_step = angle_step;
    opt.scale_min = scale_min;
    opt.scale_max = scale_max;
    opt.scale_step = scale_step;
    opt.threshold = threshold;

    slimcv::GeneralizedHoughResult res;
    {
        b::gil_scoped_release release;
        res = slimcv::hough_generalized(
            img.data.data(), img.height, img.width,
            tpl.data.data(), tpl.height, tpl.width, opt);
    }

    const Py_ssize_t n = static_cast<Py_ssize_t>(res.scores.size());
    auto det_arr = sb::alloc_c_array<double>({n, 4});
    auto sco_arr = sb::alloc_c_array<double>({n});
    if (n > 0) {
        std::copy(res.detections.begin(), res.detections.end(), det_arr.mutable_data());
        std::copy(res.scores.begin(), res.scores.end(), sco_arr.mutable_data());
    }
    return b::make_tuple(std::move(det_arr), std::move(sco_arr));
}

b::list detect_and_decode_qr_py(b::handle image_obj) {
    GrayImage2D img = prepare_gray_image(image_obj, "detect_and_decode_qr");
    std::vector<slimcv::QrDetection> dets;
    {
        b::gil_scoped_release release;
        dets = slimcv::detect_and_decode_qr(img.data.data(), img.height, img.width);
    }

    b::list out;
    for (const auto& d : dets) {
        auto quad = sb::alloc_c_array<double>({4, 2});
        double* qp = quad.mutable_data();
        for (std::size_t i = 0; i < 4; ++i) {
            qp[2 * i + 0] = d.quad[i][0];
            qp[2 * i + 1] = d.quad[i][1];
        }
        out.append(b::make_tuple(b::str(d.text.c_str(), d.text.size()), std::move(quad)));
    }
    return out;
}

b::list detect_barcodes_py(b::handle image_obj) {
    GrayImage2D img = prepare_gray_image(image_obj, "detect_barcodes");
    std::vector<slimcv::BarcodeDetection> dets;
    {
        b::gil_scoped_release release;
        dets = slimcv::detect_barcodes(img.data.data(), img.height, img.width);
    }

    b::list out;
    for (const auto& d : dets) {
        auto bbox = sb::alloc_c_array<std::int64_t>({4});
        std::int64_t* bp = bbox.mutable_data();
        for (std::size_t i = 0; i < 4; ++i) bp[i] = d.bbox[i];
        out.append(b::make_tuple(
            b::str(d.symbology.c_str(), d.symbology.size()),
            b::str(d.text.c_str(), d.text.size()),
            std::move(bbox)));
    }
    return out;
}

void append_all_name(b::module_& m, const char* name) {
    if (b::hasattr(m, "__all__")) {
        b::list all = b::cast<b::list>(m.attr("__all__"));
        all.append(name);
    }
}

} // namespace

namespace slimcv::bind_api {

void register_calib3d_detectors_c6_ext(nanobind::module_& m) {
    m.def(
        "stereo_patchmatch",
        &stereo_patchmatch_py,
        "left"_a,
        "right"_a,
        "max_disparity"_a = 64,
        "patch_radius"_a = 7,
        "iterations"_a = 3,
        "gamma"_a = 10.0,
        "alpha"_a = 0.9,
        "tau_col"_a = 10.0,
        "tau_grad"_a = 2.0,
        "Bleyer-Rhemann-Rother PatchMatch Stereo returning (disparity (H, W), normals (H, W, 3)) float64.");
    append_all_name(m, "stereo_patchmatch");
}

void register_feature_detectors_c6_ext(nanobind::module_& m) {
    m.def(
        "compute_lbd",
        &compute_lbd_py,
        "image"_a,
        "lines"_a,
        "n_bands"_a = 9,
        "band_width"_a = 7,
        "Compute Zhang & Koch Line Band Descriptors of shape (L, 8 * n_bands) float64.");
    append_all_name(m, "compute_lbd");

    m.def(
        "match_lbd",
        &match_lbd_py,
        "desc1"_a,
        "desc2"_a,
        "ratio_thresh"_a = 0.8,
        "Match LBD descriptors with L2 ratio test and cross-check, returning (matches (M, 2) int64, distances (M,) float64).");
    append_all_name(m, "match_lbd");

    m.def(
        "phase_congruency",
        &phase_congruency_py,
        "image"_a,
        "n_scale"_a = 4,
        "n_orient"_a = 6,
        "min_wave_length"_a = 3.0,
        "mult"_a = 2.1,
        "sigma_onf"_a = 0.55,
        "k"_a = 2.0,
        "Kovesi 2D Log-Gabor Phase Congruency returning (pc, orientation, feature_type) float64 arrays.");
    append_all_name(m, "phase_congruency");

    m.def(
        "hough_generalized",
        &hough_generalized_py,
        "image_edges"_a,
        "template_edges"_a,
        "angle_step"_a = 15.0,
        "scale_min"_a = 1.0,
        "scale_max"_a = 1.0,
        "scale_step"_a = 0.1,
        "threshold"_a = 0.5,
        "Ballard R-table Generalized Hough Transform returning (detections (N, 4) [y, x, scale, angle_deg], scores (N,)).");
    append_all_name(m, "hough_generalized");

    m.def(
        "detect_and_decode_qr",
        &detect_and_decode_qr_py,
        "image"_a,
        "Pure-array QR Code (Versions 1..4) detector and GF(256) Reed-Solomon decoder returning list of (text, quad (4, 2) float64).");
    append_all_name(m, "detect_and_decode_qr");

    m.def(
        "detect_barcodes",
        &detect_barcodes_py,
        "image"_a,
        "Pure-array 1D barcode detector supporting Code-128, Code-39, and EAN-13 returning list of (symbology, text, bbox (4,) int64).");
    append_all_name(m, "detect_barcodes");
}

} // namespace slimcv::bind_api
