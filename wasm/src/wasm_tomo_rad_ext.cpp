#include "wasm_ndarray.hpp"
#include "slimcv/radiomics.hpp"
#include "slimcv/tomography_3d.hpp"
#include "slimcv/vlad.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::tomo_rad {

struct GlrlmWasmResult {
    WasmArray matrix;
    double sre = 0.0;
    double lre = 0.0;
    double gln = 0.0;
    double rln = 0.0;
    double rp = 0.0;
};

struct GlszmWasmResult {
    WasmArray matrix;
    double sze = 0.0;
    double lze = 0.0;
    double gln = 0.0;
    double zsn = 0.0;
    double zp = 0.0;
};

struct NgtdmWasmResult {
    WasmArray s;
    WasmArray p;
    double coarseness = 0.0;
    double contrast = 0.0;
    double busyness = 0.0;
    double complexity = 0.0;
    double strength = 0.0;
};

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

slimcv::ConeBeamFilter parse_filter_name(const std::string& name) {
    const std::string key = to_lower_ascii(name);
    if (key == "ramp") return slimcv::ConeBeamFilter::ramp;
    if (key == "shepp-logan" || key == "shepp_logan") return slimcv::ConeBeamFilter::shepp_logan;
    if (key == "cosine") return slimcv::ConeBeamFilter::cosine;
    if (key == "hamming") return slimcv::ConeBeamFilter::hamming;
    if (key == "hann") return slimcv::ConeBeamFilter::hann;
    if (key == "none") return slimcv::ConeBeamFilter::none;
    throw std::invalid_argument("Unsupported filter_name: " + name);
}

std::array<std::size_t, 3> parse_volume_shape(
    const std::vector<double>& volume_shape_js,
    std::size_t det_v,
    std::size_t det_u) {
    if (volume_shape_js.empty()) {
        return {det_v, det_u, det_u};
    }
    if (volume_shape_js.size() != 3) {
        throw std::invalid_argument("volume_shape must be empty or have length 3 (Z, Y, X)");
    }
    std::array<std::size_t, 3> out{0, 0, 0};
    for (std::size_t i = 0; i < 3; ++i) {
        const double v = volume_shape_js[i];
        if (!std::isfinite(v) || v <= 0.0 || std::floor(v) != v) {
            throw std::invalid_argument("volume_shape extents must be positive integers");
        }
        out[i] = static_cast<std::size_t>(v);
    }
    return out;
}

slimcv::ConeBeamGeometry prepare_geom(
    const WasmInputView& proj_view,
    const WasmInputView& ang_view,
    double dso,
    double dsd,
    const std::vector<double>& volume_shape_js) {
    if (proj_view.shape.size() != 3) {
        throw std::invalid_argument("projections must be a 3D array (n_angles, det_v, det_u)");
    }
    if (ang_view.shape.size() != 1) {
        throw std::invalid_argument("angles must be a 1D array");
    }
    if (ang_view.shape[0] != proj_view.shape[0]) {
        throw std::invalid_argument("angles length must match projections.shape[0]");
    }
    if (!std::isfinite(dso) || dso <= 0.0) {
        throw std::invalid_argument("dso must be finite and positive");
    }
    if (!std::isfinite(dsd) || dsd <= 0.0) {
        throw std::invalid_argument("dsd must be finite and positive");
    }

    slimcv::ConeBeamGeometry geom;
    geom.n_angles = proj_view.shape[0];
    geom.det_v = proj_view.shape[1];
    geom.det_u = proj_view.shape[2];
    geom.volume_shape = parse_volume_shape(volume_shape_js, geom.det_v, geom.det_u);
    geom.dso = dso;
    geom.dsd = dsd;
    return geom;
}

std::vector<std::uint8_t> to_mask_u8(const WasmInputView& view) {
    std::vector<std::uint8_t> out(view.n, 0);
    if (view.n == 0) return out;
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        const auto* p = view.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < view.n; ++i) {
            out[i] = p[i] ? 1 : 0;
        }
        return out;
    }
    const auto vals = view_as_const<double>(view);
    for (std::size_t i = 0; i < view.n; ++i) {
        out[i] = (vals[i] != 0.0) ? 1 : 0;
    }
    return out;
}

WasmArray transform_iradon_fdk(
    std::uintptr_t proj_ptr, int proj_dt, const std::vector<double>& proj_sh,
    std::uintptr_t ang_ptr, int ang_dt, const std::vector<double>& ang_sh,
    double dso,
    double dsd,
    const std::vector<double>& volume_shape_js,
    const std::string& filter_name) {
    const auto proj_view = WasmInputView::from_wasm_heap(proj_ptr, proj_dt, proj_sh);
    const auto ang_view = WasmInputView::from_wasm_heap(ang_ptr, ang_dt, ang_sh);
    const auto geom = prepare_geom(proj_view, ang_view, dso, dsd, volume_shape_js);
    const auto filter = parse_filter_name(filter_name);
    const auto angles = view_as_const<double>(ang_view);

    std::vector<double> vol;
    if (proj_view.dtype == WasmDType::Float32) {
        vol = slimcv::iradon_fdk_3d(
            proj_view.as_typed<float>(), angles.data(), geom, filter);
    } else {
        const auto proj = view_as_const<double>(proj_view);
        vol = slimcv::iradon_fdk_3d(
            proj.data(), angles.data(), geom, filter);
    }

    return WasmArray::from_vector(
        vol, {geom.volume_shape[0], geom.volume_shape[1], geom.volume_shape[2]});
}

WasmArray transform_iradon_cgls_3d(
    std::uintptr_t proj_ptr, int proj_dt, const std::vector<double>& proj_sh,
    std::uintptr_t ang_ptr, int ang_dt, const std::vector<double>& ang_sh,
    double dso,
    double dsd,
    const std::vector<double>& volume_shape_js,
    int num_iter,
    double damping) {
    const auto proj_view = WasmInputView::from_wasm_heap(proj_ptr, proj_dt, proj_sh);
    const auto ang_view = WasmInputView::from_wasm_heap(ang_ptr, ang_dt, ang_sh);
    const auto geom = prepare_geom(proj_view, ang_view, dso, dsd, volume_shape_js);
    const auto angles = view_as_const<double>(ang_view);

    std::vector<double> vol;
    if (proj_view.dtype == WasmDType::Float32) {
        vol = slimcv::iradon_cgls_3d(
            proj_view.as_typed<float>(), angles.data(), geom, num_iter, damping);
    } else {
        const auto proj = view_as_const<double>(proj_view);
        vol = slimcv::iradon_cgls_3d(
            proj.data(), angles.data(), geom, num_iter, damping);
    }

    return WasmArray::from_vector(
        vol, {geom.volume_shape[0], geom.volume_shape[1], geom.volume_shape[2]});
}

GlrlmWasmResult measure_radiomics_glrlm(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    bool has_mask,
    int levels,
    const std::vector<double>& distances_js) {
    if (levels < 1) {
        throw std::invalid_argument("levels must be at least 1");
    }
    const auto img_view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto img = view_as_const<double>(img_view);

    std::vector<std::uint8_t> mask_u8;
    const std::uint8_t* m_ptr = nullptr;
    if (has_mask) {
        const auto mask_view = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
        if (mask_view.shape != img_view.shape) {
            throw std::invalid_argument("mask shape must match image shape");
        }
        mask_u8 = to_mask_u8(mask_view);
        m_ptr = mask_u8.data();
    }

    std::vector<std::size_t> distances;
    if (distances_js.empty()) {
        distances.push_back(1);
    } else {
        for (double d : distances_js) {
            if (!std::isfinite(d) || d < 1.0 || std::floor(d) != d) {
                throw std::invalid_argument("distances must contain positive integers");
            }
            distances.push_back(static_cast<std::size_t>(d));
        }
    }

    const auto res = slimcv::radiomics_glrlm(
        img.data(), img_view.shape, m_ptr,
        static_cast<std::size_t>(levels), distances);

    GlrlmWasmResult out;
    out.matrix = WasmArray::from_vector(res.matrix, {res.levels, res.max_run_length});
    out.sre = res.sre;
    out.lre = res.lre;
    out.gln = res.gln;
    out.rln = res.rln;
    out.rp = res.rp;
    return out;
}

GlszmWasmResult measure_radiomics_glszm(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    bool has_mask,
    int levels) {
    if (levels < 1) {
        throw std::invalid_argument("levels must be at least 1");
    }
    const auto img_view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto img = view_as_const<double>(img_view);

    std::vector<std::uint8_t> mask_u8;
    const std::uint8_t* m_ptr = nullptr;
    if (has_mask) {
        const auto mask_view = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
        if (mask_view.shape != img_view.shape) {
            throw std::invalid_argument("mask shape must match image shape");
        }
        mask_u8 = to_mask_u8(mask_view);
        m_ptr = mask_u8.data();
    }

    const auto res = slimcv::radiomics_glszm(
        img.data(), img_view.shape, m_ptr, static_cast<std::size_t>(levels));

    GlszmWasmResult out;
    out.matrix = WasmArray::from_vector(res.matrix, {res.levels, res.max_zone_size});
    out.sze = res.sze;
    out.lze = res.lze;
    out.gln = res.gln;
    out.zsn = res.zsn;
    out.zp = res.zp;
    return out;
}

NgtdmWasmResult measure_radiomics_ngtdm(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    bool has_mask,
    int levels,
    int distance) {
    if (levels < 1) {
        throw std::invalid_argument("levels must be at least 1");
    }
    if (distance < 1) {
        throw std::invalid_argument("distance must be at least 1");
    }
    const auto img_view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto img = view_as_const<double>(img_view);

    std::vector<std::uint8_t> mask_u8;
    const std::uint8_t* m_ptr = nullptr;
    if (has_mask) {
        const auto mask_view = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
        if (mask_view.shape != img_view.shape) {
            throw std::invalid_argument("mask shape must match image shape");
        }
        mask_u8 = to_mask_u8(mask_view);
        m_ptr = mask_u8.data();
    }

    const auto res = slimcv::radiomics_ngtdm(
        img.data(), img_view.shape, m_ptr,
        static_cast<std::size_t>(levels), static_cast<std::size_t>(distance));

    NgtdmWasmResult out;
    out.s = WasmArray::from_vector(res.s, {res.levels});
    out.p = WasmArray::from_vector(res.p, {res.levels});
    out.coarseness = res.coarseness;
    out.contrast = res.contrast;
    out.busyness = res.busyness;
    out.complexity = res.complexity;
    out.strength = res.strength;
    return out;
}

WasmArray feature_vlad_encode(
    std::uintptr_t desc_ptr, int desc_dt, const std::vector<double>& desc_sh,
    std::uintptr_t cb_ptr, int cb_dt, const std::vector<double>& cb_sh,
    bool power_norm,
    bool intra_norm,
    bool l2_norm) {
    const auto desc_view = WasmInputView::from_wasm_heap(desc_ptr, desc_dt, desc_sh);
    const auto cb_view = WasmInputView::from_wasm_heap(cb_ptr, cb_dt, cb_sh);

    if (desc_view.shape.size() != 2 || cb_view.shape.size() != 2) {
        throw std::invalid_argument("descriptors and codebook must be 2D arrays");
    }
    if (cb_view.shape[0] == 0 || cb_view.shape[1] == 0) {
        throw std::invalid_argument("codebook must have positive shape (K, D)");
    }
    if (desc_view.shape[1] != cb_view.shape[1]) {
        throw std::invalid_argument("descriptors and codebook must have matching feature dimension D");
    }

    const std::size_t n_desc = desc_view.shape[0];
    const std::size_t k = cb_view.shape[0];
    const std::size_t d = cb_view.shape[1];

    std::vector<double> vlad;
    if (desc_view.dtype == WasmDType::Float32 && cb_view.dtype == WasmDType::Float32) {
        vlad = slimcv::vlad_encode(
            desc_view.as_typed<float>(), n_desc,
            cb_view.as_typed<float>(), k, d,
            power_norm, intra_norm, l2_norm);
    } else {
        const auto desc_f64 = view_as_const<double>(desc_view);
        const auto cb_f64 = view_as_const<double>(cb_view);
        vlad = slimcv::vlad_encode(
            desc_f64.data(), n_desc,
            cb_f64.data(), k, d,
            power_norm, intra_norm, l2_norm);
    }

    return WasmArray::from_vector(vlad, {k * d});
}

}  // namespace

}  // namespace slimcv::wasm::tomo_rad

EMSCRIPTEN_BINDINGS(slimcv_tomo_rad_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::tomo_rad;

    value_object<GlrlmWasmResult>("measure_GlrlmResult")
        .field("matrix", &GlrlmWasmResult::matrix)
        .field("sre", &GlrlmWasmResult::sre)
        .field("lre", &GlrlmWasmResult::lre)
        .field("gln", &GlrlmWasmResult::gln)
        .field("rln", &GlrlmWasmResult::rln)
        .field("rp", &GlrlmWasmResult::rp);

    value_object<GlszmWasmResult>("measure_GlszmResult")
        .field("matrix", &GlszmWasmResult::matrix)
        .field("sze", &GlszmWasmResult::sze)
        .field("lze", &GlszmWasmResult::lze)
        .field("gln", &GlszmWasmResult::gln)
        .field("zsn", &GlszmWasmResult::zsn)
        .field("zp", &GlszmWasmResult::zp);

    value_object<NgtdmWasmResult>("measure_NgtdmResult")
        .field("s", &NgtdmWasmResult::s)
        .field("p", &NgtdmWasmResult::p)
        .field("coarseness", &NgtdmWasmResult::coarseness)
        .field("contrast", &NgtdmWasmResult::contrast)
        .field("busyness", &NgtdmWasmResult::busyness)
        .field("complexity", &NgtdmWasmResult::complexity)
        .field("strength", &NgtdmWasmResult::strength);

    function("transform_iradon_fdk", &transform_iradon_fdk);
    function("transform_iradon_cgls_3d", &transform_iradon_cgls_3d);
    function("measure_radiomics_glrlm", &measure_radiomics_glrlm);
    function("measure_radiomics_glszm", &measure_radiomics_glszm);
    function("measure_radiomics_ngtdm", &measure_radiomics_ngtdm);
    function("feature_vlad_encode", &feature_vlad_encode);
}
