#include "bind_api_common.hpp"
#include "slimcv/radiomics.hpp"
#include "slimcv/tomography_3d.hpp"
#include "slimcv/vlad.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <cctype>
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

void require_real_numeric(const b::array& arr, const char* name) {
    const char kind = arr.dtype().kind();
    if (!std::strchr("biuf", kind) || arr.dtype().itemsize() > 8) {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

slimcv::ConeBeamFilter parse_cone_beam_filter(nb::handle filter_obj) {
    if (filter_obj.is_none()) {
        return slimcv::ConeBeamFilter::none;
    }
    if (!nb::isinstance<nb::str>(filter_obj)) {
        throw nb::type_error("filter_name must be a string or None");
    }
    const std::string raw = nb::cast<std::string>(filter_obj);
    const std::string key = to_lower_ascii(raw);
    if (key == "ramp") return slimcv::ConeBeamFilter::ramp;
    if (key == "shepp-logan" || key == "shepp_logan") return slimcv::ConeBeamFilter::shepp_logan;
    if (key == "cosine") return slimcv::ConeBeamFilter::cosine;
    if (key == "hamming") return slimcv::ConeBeamFilter::hamming;
    if (key == "hann") return slimcv::ConeBeamFilter::hann;
    if (key == "none") return slimcv::ConeBeamFilter::none;
    throw nb::value_error(
        ("unsupported filter_name: '" + raw +
         "' (expected 'ramp', 'shepp-logan', 'cosine', 'hamming', 'hann', or 'none')").c_str());
}

std::array<std::size_t, 3> parse_volume_shape(
    nb::handle volume_shape_obj,
    std::size_t det_v,
    std::size_t det_u) {
    if (volume_shape_obj.is_none()) {
        return {det_v, det_u, det_u};
    }
    auto seq = b::snapshot_sequence_tuple(
        volume_shape_obj,
        "volume_shape must be None or a sequence of 3 positive integers (Z, Y, X)");
    if (seq.size() != 3) {
        throw nb::value_error("volume_shape must have length 3 (Z, Y, X)");
    }
    std::array<std::size_t, 3> out{0, 0, 0};
    for (std::size_t i = 0; i < 3; ++i) {
        if (!PyIndex_Check(seq[i].ptr())) {
            throw nb::type_error("volume_shape elements must be integers");
        }
        const Py_ssize_t v = PyNumber_AsSsize_t(seq[i].ptr(), PyExc_OverflowError);
        if (v == -1 && PyErr_Occurred()) {
            throw nb::python_error();
        }
        if (v <= 0) {
            throw nb::value_error("volume_shape elements must be positive");
        }
        out[i] = static_cast<std::size_t>(v);
    }
    return out;
}

void prepare_cone_beam_inputs(
    nb::handle projections_obj,
    nb::handle angles_obj,
    double dso,
    double dsd,
    nb::handle volume_shape_obj,
    b::array& out_proj_arr,
    slimcv::ConeBeamGeometry& geom,
    b::array_t<double, b::array::c_style>& out_angles_arr,
    bool& is_f32) {
    if (!std::isfinite(dso) || dso <= 0.0) {
        throw nb::value_error("dso must be finite and positive");
    }
    if (!std::isfinite(dsd) || dsd <= 0.0) {
        throw nb::value_error("dsd must be finite and positive");
    }

    auto proj_raw = b::as_array(projections_obj);
    b::check_array_storage_with_buffers(proj_raw);
    require_real_numeric(proj_raw, "projections");
    if (proj_raw.ndim() != 3) {
        throw nb::value_error("projections must be a 3D array (n_angles, det_v, det_u)");
    }
    if (proj_raw.shape(0) <= 0 || proj_raw.shape(1) <= 0 || proj_raw.shape(2) <= 0) {
        throw nb::value_error("projections dimensions must be positive");
    }

    auto ang_raw = b::as_array(angles_obj);
    b::check_array_storage_with_buffers(ang_raw);
    require_real_numeric(ang_raw, "angles");
    if (ang_raw.ndim() != 1) {
        throw nb::value_error("angles must be a 1D array");
    }
    if (ang_raw.shape(0) != proj_raw.shape(0)) {
        throw nb::value_error("angles length must match projections.shape[0]");
    }

    const std::size_t n_ang = static_cast<std::size_t>(proj_raw.shape(0));
    const std::size_t dv = static_cast<std::size_t>(proj_raw.shape(1));
    const std::size_t du = static_cast<std::size_t>(proj_raw.shape(2));

    geom.n_angles = n_ang;
    geom.det_v = dv;
    geom.det_u = du;
    geom.volume_shape = parse_volume_shape(volume_shape_obj, dv, du);
    geom.dso = dso;
    geom.dsd = dsd;

    out_angles_arr = b::as_c_array<double>(ang_raw);

    if (proj_raw.dtype().num() == NPY_FLOAT &&
        b::is_aligned_c(proj_raw) &&
        b::is_native_byteorder(proj_raw.dtype())) {
        out_proj_arr = std::move(proj_raw);
        is_f32 = true;
    } else {
        out_proj_arr = b::as_c_array<double>(proj_raw);
        is_f32 = false;
    }
}

b::array_t<double> vector_to_vol_ndarray(
    const std::vector<double>& vol,
    const std::array<std::size_t, 3>& shape) {
    auto out = b::alloc_c_array<double>({
        static_cast<Py_ssize_t>(shape[0]),
        static_cast<Py_ssize_t>(shape[1]),
        static_cast<Py_ssize_t>(shape[2]),
    });
    if (!vol.empty()) {
        std::memcpy(out.mutable_data(), vol.data(), vol.size() * sizeof(double));
    }
    return out;
}

b::array_t<double> iradon_fdk_py(
    nb::handle projections,
    nb::handle angles,
    double dso,
    double dsd,
    nb::handle volume_shape,
    nb::handle filter_name) {
    const auto filter = parse_cone_beam_filter(filter_name);
    b::array proj_arr;
    b::array_t<double, b::array::c_style> ang_arr;
    slimcv::ConeBeamGeometry geom;
    bool is_f32 = false;
    prepare_cone_beam_inputs(
        projections, angles, dso, dsd, volume_shape,
        proj_arr, geom, ang_arr, is_f32);

    const double* ang_ptr = ang_arr.data();
    std::vector<double> vol;
    if (is_f32) {
        const float* p_ptr = static_cast<const float*>(proj_arr.data());
        nb::gil_scoped_release release;
        vol = slimcv::iradon_fdk_3d(p_ptr, ang_ptr, geom, filter);
    } else {
        const double* p_ptr = static_cast<const double*>(proj_arr.data());
        nb::gil_scoped_release release;
        vol = slimcv::iradon_fdk_3d(p_ptr, ang_ptr, geom, filter);
    }
    return vector_to_vol_ndarray(vol, geom.volume_shape);
}

b::array_t<double> iradon_cgls_3d_py(
    nb::handle projections,
    nb::handle angles,
    double dso,
    double dsd,
    nb::handle volume_shape,
    int num_iter,
    double damping) {
    if (num_iter < 0) {
        throw nb::value_error("num_iter must be non-negative");
    }
    if (!std::isfinite(damping) || damping < 0.0) {
        throw nb::value_error("damping must be finite and non-negative");
    }

    b::array proj_arr;
    b::array_t<double, b::array::c_style> ang_arr;
    slimcv::ConeBeamGeometry geom;
    bool is_f32 = false;
    prepare_cone_beam_inputs(
        projections, angles, dso, dsd, volume_shape,
        proj_arr, geom, ang_arr, is_f32);

    const double* ang_ptr = ang_arr.data();
    std::vector<double> vol;
    if (is_f32) {
        const float* p_ptr = static_cast<const float*>(proj_arr.data());
        nb::gil_scoped_release release;
        vol = slimcv::iradon_cgls_3d(p_ptr, ang_ptr, geom, num_iter, damping);
    } else {
        const double* p_ptr = static_cast<const double*>(proj_arr.data());
        nb::gil_scoped_release release;
        vol = slimcv::iradon_cgls_3d(p_ptr, ang_ptr, geom, num_iter, damping);
    }
    return vector_to_vol_ndarray(vol, geom.volume_shape);
}

struct RadiomicsPrepared {
    b::array_t<double, b::array::c_style> image;
    std::vector<std::size_t> shape;
    std::vector<std::uint8_t> mask_u8;
    const std::uint8_t* mask_ptr = nullptr;
};

RadiomicsPrepared prepare_radiomics_inputs(
    nb::handle image_obj,
    nb::handle mask_obj,
    Py_ssize_t levels) {
    if (levels < 1) {
        throw nb::value_error("levels must be at least 1");
    }

    auto raw_img = b::as_array(image_obj);
    b::check_array_storage_with_buffers(raw_img);
    require_real_numeric(raw_img, "image");
    if (raw_img.ndim() != 2 && raw_img.ndim() != 3) {
        throw nb::value_error("image must be a 2D or 3D array");
    }

    RadiomicsPrepared out;
    out.shape.resize(static_cast<std::size_t>(raw_img.ndim()));
    for (Py_ssize_t d = 0; d < raw_img.ndim(); ++d) {
        if (raw_img.shape(d) <= 0) {
            throw nb::value_error("image dimensions must be positive");
        }
        out.shape[static_cast<std::size_t>(d)] = static_cast<std::size_t>(raw_img.shape(d));
    }

    out.image = b::as_c_array<double>(raw_img);

    if (!mask_obj.is_none()) {
        auto raw_mask = b::as_array(mask_obj);
        b::check_array_storage_with_buffers(raw_mask);
        require_real_numeric(raw_mask, "mask");
        if (!b::shapes_equal(raw_mask, out.image)) {
            throw nb::value_error("mask shape must match image shape");
        }
        const std::size_t total = static_cast<std::size_t>(raw_mask.size());
        out.mask_u8.resize(total);
        const int dt = raw_mask.dtype().num();
        if (dt == NPY_BOOL || dt == NPY_UINT8) {
            auto c_mask = b::as_c_array<std::uint8_t>(raw_mask);
            const std::uint8_t* src = c_mask.data();
            for (std::size_t i = 0; i < total; ++i) {
                out.mask_u8[i] = (src[i] != 0) ? 1 : 0;
            }
        } else {
            auto c_mask = b::as_c_array<double>(raw_mask);
            const double* src = c_mask.data();
            for (std::size_t i = 0; i < total; ++i) {
                out.mask_u8[i] = (src[i] != 0.0) ? 1 : 0;
            }
        }
        out.mask_ptr = out.mask_u8.data();
    }

    return out;
}

std::vector<std::size_t> parse_glrlm_distances(nb::handle distances_obj) {
    if (PyIndex_Check(distances_obj.ptr()) &&
        (!PyArray_Check(distances_obj.ptr()) || b::as_array(distances_obj).ndim() == 0)) {
        const Py_ssize_t v = PyNumber_AsSsize_t(distances_obj.ptr(), PyExc_OverflowError);
        if (v == -1 && PyErr_Occurred()) throw nb::python_error();
        if (v < 1) throw nb::value_error("distances must contain positive integers");
        return {static_cast<std::size_t>(v)};
    }
    auto seq = b::snapshot_sequence_tuple(
        distances_obj, "distances must be a sequence of positive integers");
    if (seq.size() == 0) {
        throw nb::value_error("distances cannot be empty");
    }
    std::vector<std::size_t> out;
    out.reserve(seq.size());
    for (std::size_t i = 0; i < seq.size(); ++i) {
        if (!PyIndex_Check(seq[i].ptr())) {
            throw nb::type_error("distances elements must be integers");
        }
        const Py_ssize_t v = PyNumber_AsSsize_t(seq[i].ptr(), PyExc_OverflowError);
        if (v == -1 && PyErr_Occurred()) throw nb::python_error();
        if (v < 1) throw nb::value_error("distances must contain positive integers");
        out.push_back(static_cast<std::size_t>(v));
    }
    return out;
}

nb::dict radiomics_glrlm_py(
    nb::handle image,
    nb::handle mask,
    Py_ssize_t levels,
    nb::handle distances) {
    const auto dists = parse_glrlm_distances(distances);
    auto prep = prepare_radiomics_inputs(image, mask, levels);

    slimcv::GlrlmResult res;
    {
        const double* img_ptr = prep.image.data();
        const std::span<const std::size_t> shape_sp(prep.shape);
        const std::span<const std::size_t> dist_sp(dists);
        nb::gil_scoped_release release;
        res = slimcv::radiomics_glrlm(
            img_ptr, shape_sp, prep.mask_ptr, static_cast<std::size_t>(levels), dist_sp);
    }

    auto mat = b::alloc_c_array<double>({
        static_cast<Py_ssize_t>(res.levels),
        static_cast<Py_ssize_t>(res.max_run_length),
    });
    if (!res.matrix.empty()) {
        std::memcpy(mat.mutable_data(), res.matrix.data(), res.matrix.size() * sizeof(double));
    }

    nb::dict out;
    out["matrix"] = std::move(mat);
    out["sre"] = res.sre;
    out["lre"] = res.lre;
    out["gln"] = res.gln;
    out["rln"] = res.rln;
    out["rp"] = res.rp;
    return out;
}

nb::dict radiomics_glszm_py(
    nb::handle image,
    nb::handle mask,
    Py_ssize_t levels) {
    auto prep = prepare_radiomics_inputs(image, mask, levels);

    slimcv::GlszmResult res;
    {
        const double* img_ptr = prep.image.data();
        const std::span<const std::size_t> shape_sp(prep.shape);
        nb::gil_scoped_release release;
        res = slimcv::radiomics_glszm(
            img_ptr, shape_sp, prep.mask_ptr, static_cast<std::size_t>(levels));
    }

    auto mat = b::alloc_c_array<double>({
        static_cast<Py_ssize_t>(res.levels),
        static_cast<Py_ssize_t>(res.max_zone_size),
    });
    if (!res.matrix.empty()) {
        std::memcpy(mat.mutable_data(), res.matrix.data(), res.matrix.size() * sizeof(double));
    }

    nb::dict out;
    out["matrix"] = std::move(mat);
    out["sze"] = res.sze;
    out["lze"] = res.lze;
    out["gln"] = res.gln;
    out["zsn"] = res.zsn;
    out["zp"] = res.zp;
    return out;
}

nb::dict radiomics_ngtdm_py(
    nb::handle image,
    nb::handle mask,
    Py_ssize_t levels,
    Py_ssize_t distance) {
    if (distance < 1) {
        throw nb::value_error("distance must be at least 1");
    }
    auto prep = prepare_radiomics_inputs(image, mask, levels);

    slimcv::NgtdmResult res;
    {
        const double* img_ptr = prep.image.data();
        const std::span<const std::size_t> shape_sp(prep.shape);
        nb::gil_scoped_release release;
        res = slimcv::radiomics_ngtdm(
            img_ptr, shape_sp, prep.mask_ptr,
            static_cast<std::size_t>(levels), static_cast<std::size_t>(distance));
    }

    auto s_arr = b::alloc_c_array<double>({static_cast<Py_ssize_t>(res.levels)});
    auto p_arr = b::alloc_c_array<double>({static_cast<Py_ssize_t>(res.levels)});
    if (!res.s.empty()) {
        std::memcpy(s_arr.mutable_data(), res.s.data(), res.s.size() * sizeof(double));
        std::memcpy(p_arr.mutable_data(), res.p.data(), res.p.size() * sizeof(double));
    }

    nb::dict out;
    out["s"] = std::move(s_arr);
    out["p"] = std::move(p_arr);
    out["coarseness"] = res.coarseness;
    out["contrast"] = res.contrast;
    out["busyness"] = res.busyness;
    out["complexity"] = res.complexity;
    out["strength"] = res.strength;
    return out;
}

b::array_t<double> vlad_encode_py(
    nb::handle descriptors,
    nb::handle codebook,
    bool power_norm,
    bool intra_norm,
    bool l2_norm) {
    auto desc_raw = b::as_array(descriptors);
    auto cb_raw = b::as_array(codebook);
    b::check_array_storage_with_buffers(desc_raw);
    b::check_array_storage_with_buffers(cb_raw);
    require_real_numeric(desc_raw, "descriptors");
    require_real_numeric(cb_raw, "codebook");

    if (desc_raw.ndim() != 2) {
        throw nb::value_error("descriptors must be a 2D array (N, D)");
    }
    if (cb_raw.ndim() != 2) {
        throw nb::value_error("codebook must be a 2D array (K, D)");
    }
    if (cb_raw.shape(0) <= 0 || cb_raw.shape(1) <= 0) {
        throw nb::value_error("codebook must have positive shape (K, D)");
    }
    if (desc_raw.shape(1) != cb_raw.shape(1)) {
        throw nb::value_error("descriptors and codebook must have the same feature dimension D");
    }

    const std::size_t n_desc = static_cast<std::size_t>(desc_raw.shape(0));
    const std::size_t n_clusters = static_cast<std::size_t>(cb_raw.shape(0));
    const std::size_t dim = static_cast<std::size_t>(cb_raw.shape(1));

    const bool both_f32 =
        desc_raw.dtype().num() == NPY_FLOAT && cb_raw.dtype().num() == NPY_FLOAT &&
        b::is_aligned_c(desc_raw) && b::is_aligned_c(cb_raw) &&
        b::is_native_byteorder(desc_raw.dtype()) && b::is_native_byteorder(cb_raw.dtype());

    std::vector<double> vlad;
    if (both_f32) {
        const float* d_ptr = static_cast<const float*>(desc_raw.data());
        const float* c_ptr = static_cast<const float*>(cb_raw.data());
        nb::gil_scoped_release release;
        vlad = slimcv::vlad_encode(
            d_ptr, n_desc, c_ptr, n_clusters, dim, power_norm, intra_norm, l2_norm);
    } else {
        auto desc_f64 = b::as_c_array<double>(desc_raw);
        auto cb_f64 = b::as_c_array<double>(cb_raw);
        const double* d_ptr = desc_f64.data();
        const double* c_ptr = cb_f64.data();
        nb::gil_scoped_release release;
        vlad = slimcv::vlad_encode(
            d_ptr, n_desc, c_ptr, n_clusters, dim, power_norm, intra_norm, l2_norm);
    }

    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(vlad.size())});
    if (!vlad.empty()) {
        std::memcpy(out.mutable_data(), vlad.data(), vlad.size() * sizeof(double));
    }
    return out;
}

}  // namespace

void bind_tomo3d_transform(nanobind::module_& sub, nanobind::list& names) {
    sub.def("iradon_fdk", &iradon_fdk_py,
            "projections"_a, "angles"_a, nb::kw_only(),
            "dso"_a = 200.0, "dsd"_a = 400.0,
            "volume_shape"_a = nb::none(), "filter_name"_a = "ramp");
    names.append("iradon_fdk");

    sub.def("iradon_cgls_3d", &iradon_cgls_3d_py,
            "projections"_a, "angles"_a, nb::kw_only(),
            "dso"_a = 200.0, "dsd"_a = 400.0,
            "volume_shape"_a = nb::none(), "num_iter"_a = 15, "damping"_a = 0.0);
    names.append("iradon_cgls_3d");

    static PyMethodDef tomo_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(iradon_fdk, "projections, angles, *, dso=200.0, dsd=400.0, volume_shape=None, filter_name='ramp'"),
        SLIMCV_EXPOSE_SIGNATURE(iradon_cgls_3d, "projections, angles, *, dso=200.0, dsd=400.0, volume_shape=None, num_iter=15, damping=0.0"),
    };
    for (auto& def : tomo_functions) {
        b::expose_signature(sub, def);
    }
}

void bind_radiomics_measure(nanobind::module_& sub, nanobind::list& names) {
    sub.def("radiomics_glrlm", &radiomics_glrlm_py,
            "image"_a, nb::kw_only(),
            "mask"_a = nb::none(), "levels"_a = 32,
            "distances"_a = nb::make_tuple(1));
    names.append("radiomics_glrlm");

    sub.def("radiomics_glszm", &radiomics_glszm_py,
            "image"_a, nb::kw_only(),
            "mask"_a = nb::none(), "levels"_a = 32);
    names.append("radiomics_glszm");

    sub.def("radiomics_ngtdm", &radiomics_ngtdm_py,
            "image"_a, nb::kw_only(),
            "mask"_a = nb::none(), "levels"_a = 32, "distance"_a = 1);
    names.append("radiomics_ngtdm");

    static PyMethodDef rad_functions[] = {
        // inspect on Python 3.10–3.11 strips commas immediately before ')'.
        // It splits on LF, so CRLF keeps a line break between the comma and ')'.
        SLIMCV_EXPOSE_SIGNATURE(radiomics_glrlm, "image, *, mask=None, levels=32, distances=(1,\r\n)"),
        SLIMCV_EXPOSE_SIGNATURE(radiomics_glszm, "image, *, mask=None, levels=32"),
        SLIMCV_EXPOSE_SIGNATURE(radiomics_ngtdm, "image, *, mask=None, levels=32, distance=1"),
    };
    for (auto& def : rad_functions) {
        b::expose_signature(sub, def);
    }
}

void bind_vlad_feature(nanobind::module_& sub, nanobind::list& names) {
    sub.def("vlad_encode", &vlad_encode_py,
            "descriptors"_a, "codebook"_a, nb::kw_only(),
            "power_norm"_a = true, "intra_norm"_a = true, "l2_norm"_a = true);
    names.append("vlad_encode");

    static PyMethodDef vlad_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(vlad_encode, "descriptors, codebook, *, power_norm=True, intra_norm=True, l2_norm=True"),
    };
    for (auto& def : vlad_functions) {
        b::expose_signature(sub, def);
    }
}
