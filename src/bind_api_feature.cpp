#include "bind_api_feature.hpp"

namespace {
// CPython exposes inspectable signatures for builtins through their method
// specifications. Keep nanobind responsible for all argument conversion.
PyObject *forward_call(PyObject *fn, PyObject *const *args, Py_ssize_t n, PyObject *kw) {
    return PyObject_Vectorcall(fn, args, size_t(n), kw);
}
void expose(nb::handle owner, PyMethodDef &def, bool method = false) {
    auto target = owner.attr(def.ml_name);
    auto mod = owner.attr(method ? "__module__" : "__name__");
    auto fn = nb::steal<nb::object>(PyCFunction_NewEx(&def, target.ptr(), mod.ptr()));
    if (!fn.is_valid())
        throw nb::python_error();
    if (method)
        fn = nb::steal<nb::object>(PyInstanceMethod_New(fn.ptr()));
    owner.attr(def.ml_name) = fn;
}
#define FEATURE_SIGNATURE(name, args)                                                                        \
    {#name, reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(forward_call)),                  \
     METH_FASTCALL | METH_KEYWORDS, #name "(" args ")\n--\n\n"}
} // namespace

void bind_api_feature(nb::module_ &m) {
    using namespace slimcv::feature_api;
    auto feature = m.def_submodule("feature", "Image features, descriptors and detectors.");
    bind_tensors(feature);
    bind_peaks(feature);
    bind_descriptors(feature);
    bind_texture(feature);
    bind_detectors(feature);
    bind_orb(feature);
    bind_sift(feature);
    bind_fisher(feature);
    static PyMethodDef functions[] = {
        FEATURE_SIGNATURE(
            hessian_matrix,
            "image, sigma=1, mode='constant', cval=0, order='rc', use_gaussian_derivatives=None"),
        FEATURE_SIGNATURE(hessian_matrix_det, "image, sigma=1, approximate=True"),
        FEATURE_SIGNATURE(hessian_matrix_eigvals, "H_elems"),
        FEATURE_SIGNATURE(shape_index, "image, sigma=1, mode='constant', cval=0"),
        FEATURE_SIGNATURE(structure_tensor, "image, sigma=1, mode='constant', cval=0, order='rc'"),
        FEATURE_SIGNATURE(structure_tensor_eigenvalues, "A_elems"),
        FEATURE_SIGNATURE(corner_harris, "image, method='k', k=0.05, eps=1e-06, sigma=1"),
        FEATURE_SIGNATURE(corner_shi_tomasi, "image, sigma=1"),
        FEATURE_SIGNATURE(corner_foerstner, "image, sigma=1"),
        FEATURE_SIGNATURE(corner_kitchen_rosenfeld, "image, mode='constant', cval=0"),
        FEATURE_SIGNATURE(corner_moravec, "image, window_size=1"),
        FEATURE_SIGNATURE(corner_fast, "image, n=12, threshold=0.15"),
        FEATURE_SIGNATURE(corner_orientations, "image, corners, mask"),
        FEATURE_SIGNATURE(corner_peaks, "image, min_distance=1, threshold_abs=None, threshold_rel=None, "
                                        "exclude_border=True, indices=True, num_peaks=1e999, footprint=None, "
                                        "labels=None, *, num_peaks_per_label=1e999, p_norm=1e999"),
        FEATURE_SIGNATURE(corner_subpix, "image, corners, window_size=11, alpha=0.99"),
        FEATURE_SIGNATURE(draw_multiblock_lbp,
                          "image, r, c, width, height, lbp_code=0, color_greater_block=(1, 1, 1), "
                          "color_less_block=(0, 0.69, 0.96), alpha=0.5"),
        FEATURE_SIGNATURE(multiblock_lbp, "int_image, r, c, width, height"),
        FEATURE_SIGNATURE(draw_haar_like_feature,
                          "image, r, c, width, height, feature_coord, color_positive_block=(1.0, 0.0, 0.0), "
                          "color_negative_block=(0.0, 1.0, 0.0), alpha=0.5, max_n_features=None, rng=None"),
        FEATURE_SIGNATURE(haar_like_feature,
                          "int_image, r, c, width, height, feature_type=None, feature_coord=None"),
        FEATURE_SIGNATURE(haar_like_feature_coord, "width, height, feature_type=None"),
        FEATURE_SIGNATURE(match_descriptors, "descriptors1, descriptors2, metric=None, p=2, "
                                             "max_distance=1e999, cross_check=True, max_ratio=1.0"),
        FEATURE_SIGNATURE(blob_dog, "image, min_sigma=1, max_sigma=50, sigma_ratio=1.6, threshold=0.5, "
                                    "overlap=0.5, *, threshold_rel=None, exclude_border=False"),
        FEATURE_SIGNATURE(blob_doh, "image, min_sigma=1, max_sigma=30, num_sigma=10, threshold=0.01, "
                                    "overlap=0.5, log_scale=False, *, threshold_rel=None"),
        FEATURE_SIGNATURE(blob_log,
                          "image, min_sigma=1, max_sigma=50, num_sigma=10, threshold=0.2, overlap=0.5, "
                          "log_scale=False, *, threshold_rel=None, exclude_border=False"),
        FEATURE_SIGNATURE(canny, "image, sigma=1.0, low_threshold=None, high_threshold=None, mask=None, "
                                 "use_quantiles=False, *, mode='constant', cval=0.0"),
        FEATURE_SIGNATURE(daisy, "image, step=4, radius=15, rings=3, histograms=8, orientations=8, "
                                 "normalization='l1', sigmas=None, ring_radii=None, visualize=False"),
        FEATURE_SIGNATURE(fisher_vector, "descriptors, gmm, *, improved=False, alpha=0.5"),
        FEATURE_SIGNATURE(graycomatrix,
                          "image, distances, angles, levels=None, symmetric=False, normed=False"),
        FEATURE_SIGNATURE(graycoprops, "P, prop='contrast'"),
        FEATURE_SIGNATURE(
            hog,
            "image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(3, 3), block_norm='L2-Hys', "
            "visualize=False, transform_sqrt=False, feature_vector=True, *, channel_axis=None"),
        FEATURE_SIGNATURE(learn_gmm, "descriptors, *, n_modes=32, gm_args=None"),
        FEATURE_SIGNATURE(local_binary_pattern, "image, P, R, method='default'"),
        FEATURE_SIGNATURE(match_template,
                          "image, template, pad_input=False, mode='constant', constant_values=0"),
        FEATURE_SIGNATURE(multiscale_basic_features,
                          "image, intensity=True, edges=True, texture=True, sigma_min=0.5, sigma_max=16, "
                          "num_sigma=None, workers=None, *, channel_axis=None"),
        FEATURE_SIGNATURE(
            peak_local_max,
            "image, min_distance=1, threshold_abs=None, threshold_rel=None, exclude_border=True, "
            "num_peaks=1e999, footprint=None, labels=None, num_peaks_per_label=1e999, p_norm=1e999"),
    };
    for (auto &def : functions)
        expose(feature, def);
    {
        auto type = feature.attr("BRIEF");
        auto inspect = nb::module_::import_("inspect");
        type.attr("__signature__") = inspect.attr("_signature_fromstr")(
            inspect.attr("Signature"), type,
            "(descriptor_size=256, patch_size=49, mode='normal', sigma=1, rng=1)");
        static PyMethodDef methods[] = {
            FEATURE_SIGNATURE(extract, "self, image, keypoints"),
        };
        for (auto &def : methods)
            expose(type, def, true);
    }
    {
        auto type = feature.attr("CENSURE");
        auto inspect = nb::module_::import_("inspect");
        type.attr("__signature__") = inspect.attr("_signature_fromstr")(
            inspect.attr("Signature"), type,
            "(min_scale=1, max_scale=7, mode='DoB', non_max_threshold=0.15, line_threshold=10)");
        static PyMethodDef methods[] = {
            FEATURE_SIGNATURE(detect, "self, image"),
        };
        for (auto &def : methods)
            expose(type, def, true);
    }
    {
        auto type = feature.attr("Cascade");
        auto inspect = nb::module_::import_("inspect");
        type.attr("__signature__") =
            inspect.attr("_signature_fromstr")(inspect.attr("Signature"), type, "(xml_file, eps=1e-05)");
        static PyMethodDef methods[] = {
            FEATURE_SIGNATURE(_get_contiguous_integral_image, "self, img"),
            FEATURE_SIGNATURE(_get_valid_scale_factors, "self, min_size, max_size, scale_step"),
            FEATURE_SIGNATURE(_load_xml, "self, xml_file, eps=1e-05"),
            FEATURE_SIGNATURE(detect_multi_scale, "self, img, scale_factor, step_ratio, min_size, max_size, "
                                                  "min_neighbor_number=4, intersection_score_threshold=0.5"),
        };
        for (auto &def : methods)
            expose(type, def, true);
    }
    {
        auto type = feature.attr("ORB");
        auto inspect = nb::module_::import_("inspect");
        type.attr("__signature__") = inspect.attr("_signature_fromstr")(
            inspect.attr("Signature"), type,
            "(downscale=1.2, n_scales=8, n_keypoints=500, fast_n=9, fast_threshold=0.08, harris_k=0.04)");
        static PyMethodDef methods[] = {
            FEATURE_SIGNATURE(_build_pyramid, "self, image"),
            FEATURE_SIGNATURE(_detect_octave, "self, octave_image"),
            FEATURE_SIGNATURE(_extract_octave, "self, octave_image, keypoints, orientations"),
            FEATURE_SIGNATURE(detect, "self, image"),
            FEATURE_SIGNATURE(extract, "self, image, keypoints, scales, orientations"),
            FEATURE_SIGNATURE(detect_and_extract, "self, image"),
        };
        for (auto &def : methods)
            expose(type, def, true);
    }
    {
        auto type = feature.attr("SIFT");
        auto inspect = nb::module_::import_("inspect");
        type.attr("__signature__") = inspect.attr("_signature_fromstr")(
            inspect.attr("Signature"), type,
            "(upsampling=2, n_octaves=8, n_scales=3, sigma_min=1.6, sigma_in=0.5, "
            "c_dog=0.013333333333333334, c_edge=10, n_bins=36, lambda_ori=1.5, c_max=0.8, lambda_descr=6, "
            "n_hist=4, n_ori=8)");
        static PyMethodDef methods[] = {
            FEATURE_SIGNATURE(_compute_descriptor, "self, gradient_space"),
            FEATURE_SIGNATURE(_compute_orientation,
                              "self, positions_oct, scales_oct, sigmas_oct, octaves, gaussian_scalespace"),
            FEATURE_SIGNATURE(_create_scalespace, "self, image"),
            FEATURE_SIGNATURE(_find_localize_evaluate, "self, dogspace, img_shape"),
            FEATURE_SIGNATURE(_fit, "self, h"),
            FEATURE_SIGNATURE(_inrange, "self, a, dim"),
            FEATURE_SIGNATURE(_preprocess, "self, image"),
            FEATURE_SIGNATURE(_rotate, "self, row, col, angle"),
            FEATURE_SIGNATURE(_set_number_of_octaves, "self, image_shape"),
            FEATURE_SIGNATURE(detect, "self, image"),
            FEATURE_SIGNATURE(extract, "self, image"),
            FEATURE_SIGNATURE(detect_and_extract, "self, image"),
        };
        for (auto &def : methods)
            expose(type, def, true);
    }
    nb::list names;
    for (const char *name : {
             "hessian_matrix",
             "hessian_matrix_det",
             "hessian_matrix_eigvals",
             "shape_index",
             "structure_tensor",
             "structure_tensor_eigenvalues",
             "corner_harris",
             "corner_shi_tomasi",
             "corner_foerstner",
             "corner_kitchen_rosenfeld",
             "corner_moravec",
             "corner_fast",
             "corner_orientations",
             "corner_peaks",
             "corner_subpix",
             "draw_multiblock_lbp",
             "multiblock_lbp",
             "draw_haar_like_feature",
             "haar_like_feature",
             "haar_like_feature_coord",
             "match_descriptors",
             "BRIEF",
             "CENSURE",
             "Cascade",
             "ORB",
             "SIFT",
             "blob_dog",
             "blob_doh",
             "blob_log",
             "canny",
             "daisy",
             "fisher_vector",
             "graycomatrix",
             "graycoprops",
             "hog",
             "learn_gmm",
             "local_binary_pattern",
             "match_template",
             "match_template_metric",
             "multiscale_basic_features",
             "peak_local_max",
         })
        names.append(name);
    bind_features_modern(feature, names);
    bind_detectors_feature(feature, names);
    bind_mser_feature(feature, names);
    bind_affine_feature(feature, names);
    bind_vlad_feature(feature, names);
    feature.attr("__all__") = names;
    slimcv::bind_api::register_feature_detectors_c6_ext(feature);
}
