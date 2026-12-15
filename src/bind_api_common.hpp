#pragma once

#include "bind_helpers.hpp"
#include "slimcv/runtime.hpp"

#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::bindings {

// Convert any array-like Python object to an ndarray (zero-copy when already ndarray).
inline array as_array(nanobind::handle obj, int min_ndim = 0) {
    array arr;
    if (is_exact_ndarray(obj) || PyArray_Check(obj.ptr())) {
        arr = nanobind::borrow<array>(obj);
    } else {
        PyObject* raw = PyArray_FROM_OTF(obj.ptr(), NPY_NOTYPE, NPY_ARRAY_ENSUREARRAY);
        if (!raw) throw nanobind::python_error();
        arr = nanobind::steal<array>(raw);
    }
    if (min_ndim > 0 && arr.ndim() < min_ndim) {
        throw nanobind::value_error(("expected array with at least " + std::to_string(min_ndim) + " dimensions").c_str());
    }
    return arr;
}

// Convert any array-like object to a C-contiguous, aligned, native-byteorder array of T
// (zero-copy borrow when the input already satisfies those requirements).
template <typename T>
inline array_t<T, array::c_style> as_c_array(
    nanobind::handle obj,
    bool allow_buffers = true,
    const char* error_message = "unable to convert input to contiguous typed array"
) {
    if (PyArray_Check(obj.ptr())) {
        const auto arr = nanobind::borrow<array>(obj);
        if (is_aligned_c(arr) &&
            arr.dtype().num() == dtype::num_of<T>() &&
            is_native_byteorder(arr.dtype())) {
            if (allow_buffers) check_array_storage_with_buffers(arr);
            else check_array_storage(arr);
            return nanobind::borrow<array_t<T, array::c_style>>(obj);
        }
        return prepare_aligned_typed_c_array<T>(arr, allow_buffers, error_message);
    }
    PyObject* raw = PyArray_FROM_OTF(
        obj.ptr(),
        dtype::num_of<T>(),
        NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST | NPY_ARRAY_ENSUREARRAY);
    if (!raw) throw nanobind::python_error();
    auto res = nanobind::steal<array_t<T, array::c_style>>(raw);
    check_array_storage(res);
    return res;
}

template <typename T>
inline array_t<T> alloc_c_array(const std::vector<Py_ssize_t>& shape, bool zero_empty_strides = false) {
    return empty_c_array<T>(shape.data(), static_cast<int>(shape.size()), zero_empty_strides);
}

template <typename T>
inline array_t<T> alloc_c_array(std::initializer_list<Py_ssize_t> shape, bool zero_empty_strides = false) {
    return empty_c_array<T>(shape.begin(), static_cast<int>(shape.size()), zero_empty_strides);
}

inline array validate_out_array(
    nanobind::handle out,
    const std::vector<Py_ssize_t>& expected_shape,
    int expected_typenum
) {
    if (!PyArray_Check(out.ptr())) {
        throw nanobind::type_error("out must be a numpy.ndarray");
    }
    const auto arr = nanobind::borrow<array>(out);
    if ((arr.flags() & NPY_ARRAY_WRITEABLE) == 0) {
        throw nanobind::value_error("out array is read-only");
    }
    if (!shapes_equal(arr, expected_shape.data(), static_cast<Py_ssize_t>(expected_shape.size()))) {
        throw nanobind::value_error("out array has unexpected shape");
    }
    if (expected_typenum != NPY_NOTYPE &&
        (arr.dtype().num() != expected_typenum || !is_native_byteorder(arr.dtype()))) {
        throw nanobind::type_error("out array has unexpected dtype");
    }
    check_array_storage(arr);
    return arr;
}

inline Py_ssize_t normalize_axis(Py_ssize_t axis, Py_ssize_t ndim) {
    if (ndim <= 0) {
        throw nanobind::value_error("axis out of bounds for 0D array");
    }
    Py_ssize_t norm = axis < 0 ? axis + ndim : axis;
    if (norm < 0 || norm >= ndim) {
        throw nanobind::value_error("axis out of bounds for array dimension");
    }
    return norm;
}

inline std::optional<Py_ssize_t> resolve_channel_axis(nanobind::handle channel_axis, Py_ssize_t ndim) {
    if (channel_axis.is_none()) {
        return std::nullopt;
    }
    return normalize_axis(nanobind::cast<Py_ssize_t>(channel_axis), ndim);
}

inline int current_workers() {
    return slimcv::get_num_threads();
}

inline PyObject* forward_signature_call(
    PyObject* fn,
    PyObject* const* args,
    Py_ssize_t n,
    PyObject* kw
) {
    return PyObject_Vectorcall(fn, args, static_cast<std::size_t>(n), kw);
}

inline void expose_signature(nanobind::handle owner, PyMethodDef& def) {
    nanobind::object target = owner.attr(def.ml_name);
    nanobind::object mod_name = owner.attr("__name__");
    nanobind::object fn = nanobind::steal<nanobind::object>(
        PyCFunction_NewEx(&def, target.ptr(), mod_name.ptr()));
    if (!fn.is_valid()) {
        throw nanobind::python_error();
    }
    owner.attr(def.ml_name) = fn;
}

#define SLIMCV_EXPOSE_SIGNATURE(name, args)                                                     \
    {#name, reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(                         \
                ::slimcv::bindings::forward_signature_call)),                                   \
     METH_FASTCALL | METH_KEYWORDS, #name "(" args ")\n--\n\n"}

} // namespace slimcv::bindings

// Wave 1 native nanobind submodule registrars
void bind_api_util(nanobind::module_& m);
void bind_api_exposure(nanobind::module_& m);
void bind_api_registration(nanobind::module_& m);
void bind_api_draw(nanobind::module_& m);
void bind_api_data(nanobind::module_& m);
void bind_api_metrics(nanobind::module_& m);
void bind_api_color(nanobind::module_& m);

// Wave 2 native nanobind submodule registrars
void bind_api_morphology(nanobind::module_& m);
void bind_api_filters(nanobind::module_& m);
void bind_api_measure(nanobind::module_& m);

// Wave 3 native nanobind submodule registrars
void bind_api_transform(nanobind::module_& m);
void bind_api_feature(nanobind::module_& m);
void bind_api_segmentation(nanobind::module_& m);
void bind_api_restoration(nanobind::module_& m);
void bind_api_graph(nanobind::module_& m);
void bind_api_io(nanobind::module_& m);
void bind_api_future(nanobind::module_& m);
void bind_api_fft(nanobind::module_& m);
void bind_api_morphology_ext(nanobind::module_& sub, std::vector<const char*>& names);
void bind_exposed_transform(nanobind::module_& sub, nanobind::list& names);
void bind_exposed_filters(nanobind::module_& sub, nanobind::list& names);
void bind_exposed_color(nanobind::module_& sub, nanobind::list& names);
void bind_exposed_util(nanobind::module_& sub, nanobind::list& names);
void bind_exposed_morphology(nanobind::module_& sub, nanobind::list& names);
void bind_api_linalg(nanobind::module_& m);
void bind_api_optimize(nanobind::module_& m);
void bind_api_spatial(nanobind::module_& m);
void bind_sparse_linalg(nanobind::module_& sub, nanobind::list& names);
void bind_remap_transform(nanobind::module_& sub, nanobind::list& names);
void bind_usac_measure(nanobind::module_& sub, nanobind::list& names);
void bind_fast_filters(nanobind::module_& sub, nanobind::list& names);
void bind_graph_ext(nanobind::module_& sub, nanobind::list& names);
void bind_api_calib3d(nanobind::module_& m);
void bind_api_tracking(nanobind::module_& m);
void bind_api_vision3d(nanobind::module_& m);
void bind_stereo_calib3d(nanobind::module_& sub, nanobind::list& names);
void bind_optical_flow_registration(nanobind::module_& sub, nanobind::list& names);
void bind_spatial_assignment(nanobind::module_& sub, nanobind::list& names);
void bind_features_modern(nanobind::module_& sub, nanobind::list& names);
void bind_detectors_feature(nanobind::module_& sub, nanobind::list& names);
void bind_enhance_restoration(nanobind::module_& sub, nanobind::list& names);
void bind_ecc_registration(nanobind::module_& sub, nanobind::list& names);
void bind_pyramid_collapse_transform(nanobind::module_& sub, nanobind::list& names);
void bind_wavelets_fft(nanobind::module_& sub, nanobind::list& names);
void bind_hierarchies_segmentation(nanobind::module_& sub, nanobind::list& names);
void bind_hierarchies_morphology(nanobind::module_& sub, nanobind::list& names);
void bind_mser_feature(nanobind::module_& sub, nanobind::list& names);
void bind_contours_measure(nanobind::module_& sub, nanobind::list& names);
void bind_snic_segmentation(nanobind::module_& sub, nanobind::list& names);
void bind_ba_calib3d(nanobind::module_& sub, nanobind::list& names);
void bind_stitch_transform(nanobind::module_& sub, nanobind::list& names);
void bind_nonrigid_registration(nanobind::module_& sub, nanobind::list& names);
void bind_vision3d_mesh(nanobind::module_& sub, nanobind::list& names);
void bind_level_set_segmentation(nanobind::module_& sub, nanobind::list& names);
void bind_deconv_restoration(nanobind::module_& sub, nanobind::list& names);
void bind_diffusion_filters(nanobind::module_& sub, nanobind::list& names);
void bind_corr_tracking(nanobind::module_& sub, nanobind::list& names);
void bind_chords_morphology(nanobind::module_& sub, nanobind::list& names);
void bind_geometry_spatial(nanobind::module_& sub, nanobind::list& names);
void bind_tilted_transform(nanobind::module_& sub, nanobind::list& names);
void bind_histogram_exposure(nanobind::module_& sub, nanobind::list& names);
void bind_bm3d_sr_restoration(nanobind::module_& sub, nanobind::list& names);
void bind_topology_measure(nanobind::module_& sub, nanobind::list& names);
void bind_medial_3d_morphology(nanobind::module_& sub, nanobind::list& names);
void bind_affine_feature(nanobind::module_& sub, nanobind::list& names);
void bind_color_isp(nanobind::module_& sub, nanobind::list& names);
void bind_tomo3d_transform(nanobind::module_& sub, nanobind::list& names);
void bind_radiomics_measure(nanobind::module_& sub, nanobind::list& names);
void bind_vlad_feature(nanobind::module_& sub, nanobind::list& names);
void bind_slam_calib3d(nanobind::module_& sub, nanobind::list& names);
void bind_recon_vision3d(nanobind::module_& sub, nanobind::list& names);
void bind_codecs_a_io(nanobind::module_& sub, nanobind::list& names);
void bind_codecs_b_io(nanobind::module_& sub, nanobind::list& names);
void bind_mot_video_tracking(nanobind::module_& sub, nanobind::list& names);
void bind_geom2d_spatial(nanobind::module_& sub, nanobind::list& names);
void bind_geom2d_morphology(nanobind::module_& sub, nanobind::list& names);
void bind_document_transform(nanobind::module_& sub, nanobind::list& names);

namespace slimcv::bind_api {
void register_calib3d_sfm_ext(nanobind::module_& m);
void register_calib3d_detectors_c6_ext(nanobind::module_& m);
void register_vision3d_reg_ext(nanobind::module_& m);
void register_vision3d_gsplat_ext(nanobind::module_& m);
void register_restoration_comp_photo_ext(nanobind::module_& m);
void register_color_comp_photo_ext(nanobind::module_& m);
void register_transform_warp_vec_ext(nanobind::module_& m);
void register_spatial_cdt_offset_ext(nanobind::module_& m);
void register_feature_detectors_c6_ext(nanobind::module_& m);
} // namespace slimcv::bind_api
