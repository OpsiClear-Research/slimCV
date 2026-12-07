#define SLIMCV_IMPORT_NUMPY_ARRAY
#define SLIMCV_IMPORT_NUMPY_UFUNC
#include "bind_numpy.hpp"
#include "bind_api_common.hpp"
#include <numpy/ufuncobject.h>

#include "bind_core_internal.hpp"
#include "bind_api_common.hpp"
#include "simd_morphology_avx2.hpp"
#include "simd_small_edge_avx2.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/small_edge.hpp"
#include "slimcv/threshold.hpp"
#include "slimcv/image.hpp"
#include "slimcv/color.hpp"
#include "slimcv/morphology.hpp"
#include "slimcv/runtime.hpp"
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "bind_pixel_type.hpp"

void bind_extra(nanobind::module_&);
void bind_color_status(nanobind::module_&);
void bind_li(nanobind::module_&);
void bind_metrics(nanobind::module_&);
void bind_structural_similarity(nanobind::module_&);
void bind_local_extrema(nanobind::module_&);
void bind_order_angles_golden_ratio(nanobind::module_&);
void bind_draw_haar_like_feature(nanobind::module_&);
void bind_haar_like_features(nanobind::module_&);
void bind_find_contours(nanobind::module_&);
void bind_random_noise(nanobind::module_&);
void bind_random_shapes(nanobind::module_&);
void bind_match_descriptors(nanobind::module_&);
void bind_thin(nanobind::module_&);
void bind_skeletonize(nanobind::module_&);
void bind_hough_circle(nanobind::module_&);
void bind_hough_line_peaks(nanobind::module_&);
void bind_convex_hull_image(nanobind::module_&);
void bind_convex_hull_object(nanobind::module_&);
void bind_hough_circle_peaks(nanobind::module_&);
void bind_hough_ellipse(nanobind::module_&);
void bind_probabilistic_hough_line(nanobind::module_&);
void bind_medial_axis(nanobind::module_&);
void bind_hough_line(nanobind::module_&);
void bind_denoise_bilateral(nanobind::module_&);
void bind_regionprops_table(nanobind::module_&);
void bind_isotropic_morphology(nanobind::module_&);
void bind_corner_moravec(nanobind::module_&);
void bind_pearson(nanobind::module_&);
void bind_hausdorff(nanobind::module_&);
void bind_ellipsoid_stats(nanobind::module_&);
void bind_expand_labels(nanobind::module_&);
void bind_normalized_mutual_information(nanobind::module_&);
void bind_h_extrema(nanobind::module_&);
void bind_footprint_dense(nanobind::module_&);
void bind_footprint_decomposition(nanobind::module_&);
void bind_footprint_util(nanobind::module_&);
void bind_footprint_shapes(nanobind::module_&);
void bind_colocalization(nanobind::module_&);
void bind_fft(nanobind::module_&);
void bind_window(nanobind::module_&);
void bind_moments(nanobind::module_&);
void bind_moments_derived(nanobind::module_&);
void bind_polygon(nanobind::module_&);
void bind_profile_line(nanobind::module_&);
void bind_uniform_filter(nanobind::module_&);
void bind_compare_images(nanobind::module_&);
void bind_level_set(nanobind::module_&);
void bind_map_array(nanobind::module_&);
void bind_label_points(nanobind::module_&);
void bind_unique_rows(nanobind::module_&);
void bind_regular_seeds(nanobind::module_&);
void bind_montage(nanobind::module_&);
void bind_rolling_ball_kernels(nanobind::module_&);
void bind_approximate_polygon(nanobind::module_&);
void bind_subdivide_polygon(nanobind::module_&);
void bind_draw_coordinates(nanobind::module_&);
void bind_circle_perimeter(nanobind::module_&);
void bind_line_aa(nanobind::module_&);
void bind_regionprops_state(nanobind::module_&);
void bind_circle_perimeter_aa(nanobind::module_&);
void bind_line_nd(nanobind::module_&);
void bind_draw_ellipsoid(nanobind::module_&);
void bind_draw_ellipse_perimeter(nanobind::module_&);
void bind_draw_polygon(nanobind::module_&);
void bind_bezier_curve(nanobind::module_&);
void bind_draw_set_color(nanobind::module_&);
void bind_label_pair_metrics(nanobind::module_&);
void bind_find_boundaries(nanobind::module_&);
void bind_join_segmentations(nanobind::module_&);
void bind_crop(nanobind::module_&);
void bind_regular_grid(nanobind::module_&);
void bind_util_views(nanobind::module_&);
void bind_mark_boundaries(nanobind::module_&);
void bind_draw_multiblock_lbp(nanobind::module_&);
void bind_finite_radon(nanobind::module_&);
void bind_variation_of_information(nanobind::module_&);
void bind_flood_fill(nanobind::module_&);
void bind_rolling_ball(nanobind::module_&);
void bind_mesh_surface_area(nanobind::module_&);
void bind_euler_number(nanobind::module_&);
void bind_perimeter(nanobind::module_&);
void bind_perimeter_crofton(nanobind::module_&);
void bind_block_reduce(nanobind::module_&);
void bind_shannon_entropy(nanobind::module_&);
void bind_components(nanobind::module_&);
void bind_component_consumers(nanobind::module_&);
void bind_rank(nanobind::module_&);
void bind_projective(nanobind::module_&);
void bind_tv_chambolle(nanobind::module_&);
void bind_tv_bregman(nanobind::module_&);
void bind_max_tree(nanobind::module_&);
void bind_matrix_transform(nanobind::module_&);
void bind_reconstruction(nanobind::module_&);
void bind_active_contour(nanobind::module_&);
void bind_blob_detectors(nanobind::module_&);
void bind_brief(nanobind::module_&);
void bind_canny(nanobind::module_&);
void bind_cascade(nanobind::module_&);
void bind_censure(nanobind::module_&);
void bind_chan_vese(nanobind::module_&);
void bind_corner_fast(nanobind::module_&);
void bind_corner_orientations(nanobind::module_&);
void bind_data_checkerboard(nanobind::module_&);
void bind_data_loaders_a(nanobind::module_&);
void bind_data_loaders_b(nanobind::module_&);
void bind_data_shepp_logan_phantom(nanobind::module_&);
void bind_epipolar(nanobind::module_&);
void bind_feature_descriptors(nanobind::module_&);
void bind_felzenszwalb(nanobind::module_&);
void bind_fisher_vector(nanobind::module_&);
void bind_future_filters(nanobind::module_&);
void bind_geometric_models(nanobind::module_&);
void bind_graph_paths(nanobind::module_&);
void bind_graph_rag(nanobind::module_&);
void bind_gray_texture(nanobind::module_&);
void bind_io_suite(nanobind::module_&);
void bind_line_model_nd(nanobind::module_&);
void bind_marching_cubes(nanobind::module_&);
void bind_morphological_snakes(nanobind::module_&);
void bind_orb(nanobind::module_&);
void bind_peak_local_max(nanobind::module_&);
void bind_phase_cross_correlation(nanobind::module_&);
void bind_piecewise_affine(nanobind::module_&);
void bind_polygon_perimeter(nanobind::module_&);
void bind_polynomial(nanobind::module_&);
void bind_quickshift(nanobind::module_&);
void bind_random_walker(nanobind::module_&);
void bind_rectangle_perimeter(nanobind::module_&);
void bind_registration_flows(nanobind::module_&);
void bind_remove_objects_by_distance(nanobind::module_&);
void bind_resize_local_mean(nanobind::module_&);
void bind_restoration_denoise(nanobind::module_&);
void bind_restoration_extra(nanobind::module_&);
void bind_sift(nanobind::module_&);
void bind_slic(nanobind::module_&);
void bind_thin_plate_spline(nanobind::module_&);
void bind_tomography(nanobind::module_&);
void bind_warp(nanobind::module_&);
void bind_watershed(nanobind::module_&);

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
using slimcv::bindings::dtype_matches;
using slimcv::bindings::pixel_type;

namespace slimcv::bindings {

void check_image_shape(const array& a, bool rgb) {
    if (a.ndim() != (rgb ? 3 : 2) || (rgb && a.shape(2) != 3))
        throw nb::value_error(rgb ? "expected an HxWx3 RGB image" : "expected a 2D grayscale image");
    if (a.shape(0) == 0 || a.shape(1) == 0) throw nb::value_error("image must be nonempty");
}

int equivalent_real_typenum(const array& image) {
    const auto dt = image.dtype();
    const auto kind = dt.kind();
    const auto width = static_cast<std::size_t>(dt.itemsize());
    if (kind == 'f') {
        if (width == sizeof(float) && dtype_matches(dt, dtype::of<float>())) return NPY_FLOAT;
        if (width == sizeof(double) && dtype_matches(dt, dtype::of<double>())) return NPY_DOUBLE;
    } else if (kind == 'u' && width == 1 && dtype_matches(dt, dtype::of<std::uint8_t>())) {
        return NPY_UINT8;
    }
    return -1;
}

static bool identical_or_native_typenum(const dtype& actual, const dtype& expected) {
    return actual.is(expected) || (actual.num() == expected.num() && is_native_byteorder(actual));
}

PreparedExecute prepare_execute(const array& image,
                                const dtype& input_dtype,
                                const dtype& output_dtype,
                                bool flat) {
    check_array_storage_with_buffers(image);
    const auto img_dtype = image.dtype();
    const bool same_fast = identical_or_native_typenum(img_dtype, input_dtype) && is_aligned_c(image);
    auto input = same_fast ? image : array::ensure(image, array::c_style);
    if (!input) throw nb::type_error("unable to make input contiguous");
    if (!is_aligned(input)) input = copy_array(input);

    const auto input_rank = input.ndim();
    if (input_rank > numpy_max_rank) throw nb::value_error("image rank exceeds maximum");
    const auto input_size = input.size();
    Py_ssize_t in_dims[numpy_max_rank]{};
    std::copy_n(input.shape(), input_rank, in_dims);
    const auto in_dtype = input.dtype();
    if (!same_fast && !in_dtype.is(input_dtype) && !dtype_matches(in_dtype, input_dtype))
        throw nb::value_error("unexpected input dtype");
    const void* in_data = input.data();
    const auto h = static_cast<std::size_t>(flat ? input_size : in_dims[0]);
    const auto w = flat ? std::size_t{1} : static_cast<std::size_t>(in_dims[1]);
    const auto rank = flat ? int(input_rank) : 2;
    auto output = empty_c_array(output_dtype, in_dims, rank);
    // Allocation can run callbacks before the typed pointers are acquired.
    const auto post_dtype = input.dtype();
    if (input.ndim() != input_rank || input.size() != input_size ||
        !std::equal(in_dims, in_dims + input_rank, input.shape()) ||
        !is_aligned_c(input) || input.data() != in_data ||
        (!post_dtype.is(in_dtype) && !dtype_matches(post_dtype, input_dtype)))
        throw nb::value_error("input changed during output allocation");
    check_array_storage_with_buffers(input);
    auto* out_data = output.mutable_data();
    return {std::move(input), std::move(output), in_data, out_data, h, w};
}

array execute_erased(const array& image,
                     const dtype& input_dtype,
                     const dtype& output_dtype,
                     bool flat,
                     ExecuteKernel fn, const void* ctx) {
    auto prepared = prepare_execute(image, input_dtype, output_dtype, flat);
    {
        optional_gil_release release(prepared.h * prepared.w >= 4096);
        fn(prepared.source, prepared.destination, prepared.h, prepared.w, ctx);
    }
    return std::move(prepared.output);
}

array execute_real(const array& image, int typenum, bool promote_uint8, bool flat,
                   RealKernels kernels, const void* context, const char* error) {
    dtype input_dtype;
    ExecuteKernel kernel;
    switch (typenum) {
        case NPY_UINT8: input_dtype = dtype::of<std::uint8_t>(); kernel = kernels.uint8; break;
        case NPY_FLOAT: input_dtype = dtype::of<float>(); kernel = kernels.float32; break;
        case NPY_DOUBLE: input_dtype = dtype::of<double>(); kernel = kernels.float64; break;
        default: throw nb::type_error(error);
    }
    const auto output_dtype = typenum == NPY_UINT8 && promote_uint8 ? dtype::of<double>() : input_dtype;
    return execute_erased(image, input_dtype, output_dtype, flat, kernel, context);
}

} // namespace slimcv::bindings

namespace {

template<class T, bool preserve = false, bool flat = false, class F>
bindings::array execute(const bindings::array& image, F function) {
    using Output = std::conditional_t<std::is_same_v<T, std::uint8_t> && !preserve, double, T>;
    auto prepared = bindings::prepare_execute(image, bindings::dtype::of<T>(), bindings::dtype::of<Output>(), flat);
    const auto* source = static_cast<const T*>(prepared.source);
    auto* destination = static_cast<Output*>(prepared.destination);
    {
        bindings::optional_gil_release release(prepared.h * prepared.w >= 4096);
        function(source, destination, prepared.h, prepared.w);
    }
    return std::move(prepared.output);
}

template<class F>
bindings::array dispatch(const bindings::array& image, F function) {
    switch (bindings::native_real_typenum(image)) {
        case NPY_FLOAT: return execute<float>(image, function);
        case NPY_DOUBLE: return execute<double>(image, function);
        case NPY_UINT8: return execute<std::uint8_t>(image, function);
    }
    throw nb::type_error("supported dtypes are uint8, float32, and float64");
}

std::uint8_t otsu(const bindings::array& image, bool* constant = nullptr) {
    bindings::check_array_storage_with_buffers(image);
    bindings::check_image_shape(image, false);
    if (!dtype_matches(image.dtype(), bindings::dtype::of<std::uint8_t>())) throw nb::type_error("threshold_otsu requires uint8");
    auto a = bindings::array_t<std::uint8_t, bindings::array::c_style>::ensure(image);
    if (!a) throw nb::type_error("unable to make threshold_otsu input contiguous");
    const auto* data = a.data();
    const auto rows = static_cast<std::size_t>(a.shape(0));
    const auto cols = static_cast<std::size_t>(a.shape(1));
    nb::gil_scoped_release release;
    return slimcv::threshold_otsu(data, rows, cols, constant);
}

using KeywordMethod = PyObject* (*)(PyObject*, PyObject* const*, Py_ssize_t, PyObject*);

inline PyCFunction keyword_method(KeywordMethod method) {
    return reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(method));
}

inline bool has_fast_owned_layout(const PyArrayObject* raw) {
    constexpr int required = NPY_ARRAY_OWNDATA | NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED;
    PyObject* base = PyArray_BASE(raw);
    return (PyArray_FLAGS(raw) & required) == required && (!base || base == Py_None);
}

inline const PyArrayObject* fast_owned_c_aligned_array(PyObject* obj) {
    if (Py_TYPE(obj) != &PyArray_Type) return nullptr;
    const auto* raw = reinterpret_cast<const PyArrayObject*>(obj);
    return has_fast_owned_layout(raw) ? raw : nullptr;
}

inline bool revalidate_fast_array(const PyArrayObject* raw, int expected_nd,
                                  const Py_ssize_t* expected_dims, PyObject* expected_descr,
                                  const void* expected_data) {
    if (PyArray_NDIM(raw) != expected_nd || reinterpret_cast<PyObject*>(PyArray_DESCR(raw)) != expected_descr ||
        PyArray_DATA(raw) != expected_data || !has_fast_owned_layout(raw))
        return false;
    const npy_intp* dims = PyArray_DIMS(raw);
    for (int d = 0; d < expected_nd; ++d) {
        if (dims[d] != expected_dims[d]) return false;
    }
    return true;
}

PyObject* sobel_fastcall(PyObject* state, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    PyObject* orig = PyTuple_GET_ITEM(state, 0);
    if (nargs != 1 || (kwnames && PyTuple_GET_SIZE(kwnames) != 0))
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const auto* raw = fast_owned_c_aligned_array(args[0]);
    if (!raw || PyArray_NDIM(raw) != 2)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const Py_ssize_t h = PyArray_DIM(raw, 0), w = PyArray_DIM(raw, 1);
    if (h <= 0 || w <= 0)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    PyObject* descr_u8 = PyTuple_GET_ITEM(state, 1);
    PyObject* descr_f32 = PyTuple_GET_ITEM(state, 2);
    PyObject* descr_f64 = PyTuple_GET_ITEM(state, 3);
    PyObject* in_descr = reinterpret_cast<PyObject*>(PyArray_DESCR(raw));
    int kind = -1;
    std::size_t elem_size = 0;
    PyObject* out_descr = nullptr;
    if (in_descr == descr_f64) { kind = 2; elem_size = sizeof(double); out_descr = descr_f64; }
    else if (in_descr == descr_f32) { kind = 1; elem_size = sizeof(float); out_descr = descr_f32; }
    else if (in_descr == descr_u8) { kind = 0; elem_size = sizeof(std::uint8_t); out_descr = descr_f64; }
    else return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    constexpr auto max_dim = std::numeric_limits<Py_ssize_t>::max();
    const auto max_elem = std::max(sizeof(double), elem_size);
    if (h > max_dim / Py_ssize_t(max_elem) / w)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const void* in_data = PyArray_DATA(raw);
    const auto in_nbytes = std::uintptr_t(h) * std::uintptr_t(w) * elem_size;
    if (in_nbytes > std::numeric_limits<std::uintptr_t>::max() - reinterpret_cast<std::uintptr_t>(in_data))
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const Py_ssize_t dims[2]{h, w};
    try {
        auto out = bindings::empty_c_array(nb::borrow<bindings::dtype>(out_descr), dims, 2);
        if (!revalidate_fast_array(raw, 2, dims, in_descr, in_data))
            throw nb::value_error("sobel input changed during output allocation");
        void* out_data = out.mutable_data();
        const auto uh = static_cast<std::size_t>(h), uw = static_cast<std::size_t>(w);
        {
            bindings::optional_gil_release release(uh * uw >= 4096);
            if (kind == 2) slimcv::detail::sobel_2d_into(static_cast<const double*>(in_data), static_cast<double*>(out_data), uh, uw);
            else if (kind == 1) slimcv::detail::sobel_2d_into(static_cast<const float*>(in_data), static_cast<float*>(out_data), uh, uw);
            else slimcv::detail::sobel_2d_into(static_cast<const std::uint8_t*>(in_data), static_cast<double*>(out_data), uh, uw);
        }
        return out.release().ptr();
    } catch (nb::python_error& e) {
        e.restore();
        return nullptr;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

PyObject* rgb2gray_fastcall(PyObject* state, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    PyObject* orig = PyTuple_GET_ITEM(state, 0);
    if (nargs != 1 || (kwnames && PyTuple_GET_SIZE(kwnames) != 0))
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const auto* raw = fast_owned_c_aligned_array(args[0]);
    if (!raw || PyArray_NDIM(raw) != 3 || PyArray_DIM(raw, 2) != 3)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const Py_ssize_t h = PyArray_DIM(raw, 0), w = PyArray_DIM(raw, 1);
    if (h <= 0 || w <= 0)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    PyObject* descr_u8 = PyTuple_GET_ITEM(state, 1);
    PyObject* descr_f32 = PyTuple_GET_ITEM(state, 2);
    PyObject* descr_f64 = PyTuple_GET_ITEM(state, 3);
    PyObject* in_descr = reinterpret_cast<PyObject*>(PyArray_DESCR(raw));
    int kind = -1;
    std::size_t elem_size = 0;
    PyObject* out_descr = nullptr;
    if (in_descr == descr_f64) { kind = 2; elem_size = sizeof(double); out_descr = descr_f64; }
    else if (in_descr == descr_f32) { kind = 1; elem_size = sizeof(float); out_descr = descr_f32; }
    else if (in_descr == descr_u8) { kind = 0; elem_size = sizeof(std::uint8_t); out_descr = descr_f64; }
    else return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    constexpr auto max_dim = std::numeric_limits<Py_ssize_t>::max();
    const auto max_elem = std::max(sizeof(double), elem_size);
    if (h > max_dim / 3 / Py_ssize_t(max_elem) / w)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const void* in_data = PyArray_DATA(raw);
    const auto in_nbytes = std::uintptr_t(h) * std::uintptr_t(w) * 3 * elem_size;
    if (in_nbytes > std::numeric_limits<std::uintptr_t>::max() - reinterpret_cast<std::uintptr_t>(in_data))
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const Py_ssize_t expected_dims[3]{h, w, 3};
    try {
        auto out = bindings::empty_c_array(nb::borrow<bindings::dtype>(out_descr), expected_dims, 2);
        if (!revalidate_fast_array(raw, 3, expected_dims, in_descr, in_data))
            throw nb::value_error("rgb2gray input changed during output allocation");
        void* out_data = out.mutable_data();
        const auto uh = static_cast<std::size_t>(h), uw = static_cast<std::size_t>(w);
        {
            bindings::optional_gil_release release(uh * uw >= 4096);
            if (kind == 2) slimcv::rgb2gray_into(static_cast<const double*>(in_data), static_cast<double*>(out_data), uh, uw);
            else if (kind == 1) slimcv::rgb2gray_into(static_cast<const float*>(in_data), static_cast<float*>(out_data), uh, uw);
            else slimcv::rgb2gray_into(static_cast<const std::uint8_t*>(in_data), static_cast<double*>(out_data), uh, uw);
        }
        return out.release().ptr();
    } catch (nb::python_error& e) {
        e.restore();
        return nullptr;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

template<bool Erode>
PyObject* morphology_fastcall(PyObject* state, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    PyObject* orig = PyTuple_GET_ITEM(state, 0);
    if (nargs != 1 || (kwnames && PyTuple_GET_SIZE(kwnames) != 0))
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const auto* raw = fast_owned_c_aligned_array(args[0]);
    if (!raw || PyArray_NDIM(raw) != 2)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const Py_ssize_t h = PyArray_DIM(raw, 0), w = PyArray_DIM(raw, 1);
    constexpr auto limit = std::numeric_limits<Py_ssize_t>::max() / 8;
    if (h < 0 || w < 0 || h > limit || w > limit || (w && h > limit / w))
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    static constexpr slimcv::PixelType types[11] = {
        slimcv::PixelType::uint8, slimcv::PixelType::float64, slimcv::PixelType::float32,
        slimcv::PixelType::uint16, slimcv::PixelType::boolean, slimcv::PixelType::int8,
        slimcv::PixelType::int16, slimcv::PixelType::uint32, slimcv::PixelType::int32,
        slimcv::PixelType::uint64, slimcv::PixelType::int64
    };
    static constexpr std::size_t sizes[11] = {1, 8, 4, 2, 1, 1, 2, 4, 4, 8, 8};
    PyObject* in_descr = reinterpret_cast<PyObject*>(PyArray_DESCR(raw));
    int found = -1;
    for (int idx = 0; idx < 11; ++idx) {
        if (in_descr == PyTuple_GET_ITEM(state, idx + 1)) { found = idx; break; }
    }
    if (found < 0)
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const void* in_data = PyArray_DATA(raw);
    const auto in_nbytes = std::uintptr_t(h) * std::uintptr_t(w) * sizes[found];
    if (in_nbytes > std::numeric_limits<std::uintptr_t>::max() - reinterpret_cast<std::uintptr_t>(in_data))
        return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
    const Py_ssize_t dims[2]{h, w};
    try {
        auto out = bindings::empty_c_array(nb::borrow<bindings::dtype>(in_descr), dims, 2);
        if (!revalidate_fast_array(raw, 2, dims, in_descr, in_data))
            throw nb::value_error("morphology input changed during allocation");
        void* out_data = out.mutable_data();
        const auto uh = static_cast<std::size_t>(h), uw = static_cast<std::size_t>(w);
        bool ok = false;
        {
            bindings::optional_gil_release release(uh * uw >= 4096);
            ok = slimcv::detail::morphology_default_2d_into(
                in_data, out_data, types[found], uh, uw, Erode, slimcv::MorphologyMode::reflect);
        }
        if (!ok) return PyObject_Vectorcall(orig, args, static_cast<std::size_t>(nargs), kwnames);
        return out.release().ptr();
    } catch (nb::python_error& e) {
        e.restore();
        return nullptr;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

struct BuiltinWrapperTable {
    std::deque<std::string> strings;
    std::deque<PyMethodDef> defs;
};

PyObject* nb_func_fastcall_trampoline(PyObject* self, PyObject* const* args,
                                      Py_ssize_t nargs, PyObject* kwnames) {
    return PyObject_Vectorcall(self, args, static_cast<std::size_t>(nargs), kwnames);
}

void wrap_module_functions_as_builtins(nanobind::module_& m) {
    static BuiltinWrapperTable table;
    PyObject* dict = PyModule_GetDict(m.ptr());
    nanobind::object mod_name = m.attr("__name__");
    std::vector<std::pair<std::string, nanobind::object>> targets;
    PyObject *key = nullptr, *value = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(dict, &pos, &key, &value)) {
        if (!PyUnicode_Check(key)) continue;
        const char* tp_name = Py_TYPE(value)->tp_name;
        if (!tp_name || std::strcmp(tp_name, "nanobind.nb_func") != 0) continue;
        const char* kstr = PyUnicode_AsUTF8(key);
        if (!kstr) continue;
        targets.emplace_back(kstr, nanobind::borrow<nanobind::object>(value));
    }
    for (auto& [name, fn] : targets) {
        table.strings.push_back(name);
        const char* name_cstr = table.strings.back().c_str();
        const char* doc_cstr = nullptr;
        PyObject* doc_obj = PyObject_GetAttrString(fn.ptr(), "__doc__");
        if (doc_obj) {
            if (PyUnicode_Check(doc_obj)) {
                if (const char* d = PyUnicode_AsUTF8(doc_obj); d && *d) {
                    table.strings.push_back(d);
                    doc_cstr = table.strings.back().c_str();
                }
            }
            Py_DECREF(doc_obj);
        } else {
            PyErr_Clear();
        }
        table.defs.push_back(PyMethodDef{
            name_cstr,
            keyword_method(nb_func_fastcall_trampoline),
            METH_FASTCALL | METH_KEYWORDS,
            doc_cstr
        });
        PyObject* wrapped = PyCFunction_NewEx(&table.defs.back(), fn.ptr(), mod_name.ptr());
        if (!wrapped) throw nanobind::python_error();
        nanobind::object owned = nanobind::steal<nanobind::object>(wrapped);
        if (PyDict_SetItemString(dict, name_cstr, owned.ptr()) < 0)
            throw nanobind::python_error();
    }
}

} // namespace

NB_MODULE(_core, m) {
    if (_import_array() < 0) throw nanobind::python_error();
    if (_import_umath() < 0) throw nanobind::python_error();
    m.attr("_storage_cleanup") = nb::capsule(
        reinterpret_cast<void*>(1),
        [](void*) noexcept { slimcv::bindings::release_array_storage(); });
    using slimcv::bindings::check_array_storage_with_buffers;
    using slimcv::bindings::spans_overlap;

    bind_extra(m);
    bind_metrics(m);
    bind_structural_similarity(m);
    bind_local_extrema(m);
    bind_order_angles_golden_ratio(m);
    bind_draw_haar_like_feature(m);
    bind_haar_like_features(m);
    bind_find_contours(m);
    bind_random_noise(m);
    bind_random_shapes(m);
    bind_match_descriptors(m);
    bind_thin(m);
    bind_skeletonize(m);
    bind_hough_circle(m);
    bind_hough_line_peaks(m);
    bind_convex_hull_image(m);
    bind_convex_hull_object(m);
    bind_hough_circle_peaks(m);
    bind_hough_ellipse(m);
    bind_probabilistic_hough_line(m);
    bind_medial_axis(m);
    bind_hough_line(m);
    bind_denoise_bilateral(m);
    bind_regionprops_table(m);
    bind_isotropic_morphology(m);
    bind_corner_moravec(m);
    bind_pearson(m);
    bind_hausdorff(m);
    bind_ellipsoid_stats(m);
    bind_expand_labels(m);
    bind_normalized_mutual_information(m);
    bind_h_extrema(m);
    bind_footprint_dense(m);
    bind_footprint_decomposition(m);
    bind_footprint_util(m);
    bind_footprint_shapes(m);
    bind_colocalization(m);
    bind_fft(m);
    bind_window(m);
    bind_color_status(m);
    bind_moments(m);
    bind_moments_derived(m);
    bind_polygon(m);
    bind_profile_line(m);
    bind_uniform_filter(m);
    bind_compare_images(m);
    bind_level_set(m);
    bind_map_array(m);
    bind_label_points(m);
    bind_unique_rows(m);
    bind_regular_seeds(m);
    bind_montage(m);
    bind_rolling_ball_kernels(m);
    bind_approximate_polygon(m);
    bind_subdivide_polygon(m);
    bind_draw_coordinates(m);
    bind_circle_perimeter(m);
    bind_line_aa(m);
    bind_regionprops_state(m);
    bind_circle_perimeter_aa(m);
    bind_line_nd(m);
    bind_draw_ellipsoid(m);
    bind_draw_ellipse_perimeter(m);
    bind_draw_polygon(m);
    bind_bezier_curve(m);
    bind_draw_set_color(m);
    bind_label_pair_metrics(m);
    bind_find_boundaries(m);
    bind_join_segmentations(m);
    bind_crop(m);
    bind_regular_grid(m);
    bind_util_views(m);
    bind_mark_boundaries(m);
    bind_draw_multiblock_lbp(m);
    bind_finite_radon(m);
    bind_variation_of_information(m);
    bind_flood_fill(m);
    bind_rolling_ball(m);
    bind_mesh_surface_area(m);
    bind_euler_number(m);
    bind_perimeter(m);
    bind_perimeter_crofton(m);
    bind_block_reduce(m);
    bind_shannon_entropy(m);
    bind_components(m);
    bind_component_consumers(m);
    bind_rank(m);
    bind_projective(m);
    bind_tv_chambolle(m);
    bind_tv_bregman(m);
    bind_max_tree(m);
    bind_matrix_transform(m);
    bind_reconstruction(m);
    bind_active_contour(m);
    bind_blob_detectors(m);
    bind_brief(m);
    bind_canny(m);
    bind_cascade(m);
    bind_censure(m);
    bind_chan_vese(m);
    bind_corner_fast(m);
    bind_corner_orientations(m);
    bind_data_checkerboard(m);
    bind_data_loaders_a(m);
    bind_data_loaders_b(m);
    bind_data_shepp_logan_phantom(m);
    bind_epipolar(m);
    bind_feature_descriptors(m);
    bind_felzenszwalb(m);
    bind_fisher_vector(m);
    bind_future_filters(m);
    bind_geometric_models(m);
    bind_graph_paths(m);
    bind_graph_rag(m);
    bind_gray_texture(m);
    bind_io_suite(m);
    bind_line_model_nd(m);
    bind_marching_cubes(m);
    bind_morphological_snakes(m);
    bind_orb(m);
    bind_peak_local_max(m);
    bind_phase_cross_correlation(m);
    bind_piecewise_affine(m);
    bind_polygon_perimeter(m);
    bind_polynomial(m);
    bind_quickshift(m);
    bind_random_walker(m);
    bind_rectangle_perimeter(m);
    bind_registration_flows(m);
    bind_remove_objects_by_distance(m);
    bind_resize_local_mean(m);
    bind_restoration_denoise(m);
    bind_restoration_extra(m);
    bind_sift(m);
    bind_slic(m);
    bind_thin_plate_spline(m);
    bind_tomography(m);
    bind_warp(m);
    bind_watershed(m);
    bind_li(m);
    bind_core_cold(m);

    m.def("morphology", [](bindings::array image, nb::sequence footprints, int operation, int mode, double cval, nb::object out) {
        const bool fast_in = bindings::is_aligned_c(image);
        auto input = fast_in ? image : bindings::prepare_aligned_c_array(image, true, "unable to make morphology input contiguous");
        if (fast_in) check_array_storage_with_buffers(input);
        const auto in_dtype = input.dtype();
        const auto in_type = pixel_type(in_dtype);
        const auto in_ndim = input.ndim();
        if (in_ndim > bindings::numpy_max_rank) throw nb::value_error("morphology rank exceeds maximum");
        Py_ssize_t in_shape[bindings::numpy_max_rank]{};
        std::size_t sizes[bindings::numpy_max_rank]{};
        for (Py_ssize_t d = 0; d < in_ndim; ++d) {
            in_shape[d] = input.shape(d);
            sizes[d] = std::size_t(in_shape[d]);
        }
        const bool out_none = out.is_none();
        bindings::array target = out_none
            ? bindings::empty_c_array(operation >= 6 ? bindings::dtype::of<bool>() : in_dtype, in_shape, int(in_ndim))
            : nb::cast<bindings::array>(out);
        const auto out_dtype = target.dtype();
        const auto out_type = out_none
            ? (operation >= 6 ? slimcv::PixelType::boolean : in_type)
            : pixel_type(out_dtype);
        if (!out_none) {
            check_array_storage_with_buffers(target);
            if (!target.writeable()) throw nb::value_error("output array is read-only");
            if (!bindings::shapes_equal(input, target)) throw nb::value_error("output shape mismatch");
        }
        const bool direct = out_none ||
            ((target.flags() & bindings::array::c_style) && bindings::is_aligned(target) && !spans_overlap(input, target));
        bindings::array buffer = direct ? target : bindings::empty_c_array(out_dtype, in_shape, int(in_ndim));

        static constexpr std::size_t kSmallPlans = 8;
        struct PlanSlot {
            bindings::array owner{};
            Py_ssize_t shape[2]{};
            const void* data = nullptr;
            slimcv::detail::MorphologyFootprintView view{};
        };
        const auto dtype_i64 = bindings::dtype::of<std::int64_t>();
        const std::size_t seq_len = nb::len(footprints);
        PlanSlot small_plans[kSmallPlans];
        std::vector<PlanSlot> heap_plans;
        PlanSlot* plans_buf = small_plans;
        if (seq_len > kSmallPlans) {
            heap_plans.resize(seq_len);
            plans_buf = heap_plans.data();
        }
        std::size_t plan_count = 0;
        for (auto item : footprints) {
            if (plan_count >= (heap_plans.empty() ? kSmallPlans : heap_plans.size())) {
                if (heap_plans.empty()) {
                    heap_plans.reserve(plan_count + 4);
                    for (std::size_t k = 0; k < plan_count; ++k) heap_plans.push_back(std::move(small_plans[k]));
                }
                heap_plans.emplace_back();
                plans_buf = heap_plans.data();
            }
            auto tuple = nb::cast<nb::tuple>(item);
            auto fp_obj = tuple[0];
            bindings::array offsets{};
            if (nb::isinstance<bindings::array>(fp_obj)) {
                auto arr = nb::borrow<bindings::array>(fp_obj);
                const auto fp_dt = arr.dtype();
                if (bindings::is_aligned_c(arr) && arr.ndim() == 2 && arr.shape(1) == in_ndim &&
                    bindings::identical_or_native_typenum(fp_dt, dtype_i64)) {
                    check_array_storage_with_buffers(arr);
                    offsets = std::move(arr);
                }
            }
            if (!offsets) {
                auto offset_input = bindings::array::ensure(fp_obj);
                if (!offset_input) throw nb::value_error("footprint rank mismatch");
                check_array_storage_with_buffers(offset_input);
                auto coerced = bindings::array_t<std::int64_t, bindings::array::c_style | bindings::array::forcecast>::ensure(offset_input);
                if (!coerced || coerced.ndim() != 2 || coerced.shape(1) != in_ndim)
                    throw nb::value_error("footprint rank mismatch");
                offsets = bindings::is_aligned(coerced) ? bindings::array(std::move(coerced)) : bindings::copy_array(coerced);
            }
            PlanSlot& slot = plans_buf[plan_count];
            slot.shape[0] = offsets.shape(0);
            slot.shape[1] = offsets.shape(1);
            slot.data = offsets.data();
            slot.view.offsets = static_cast<const std::int64_t*>(slot.data);
            slot.view.offset_count = std::size_t(offsets.size());
            slot.view.iterations = nb::cast<std::int64_t>(tuple[1]);
            slot.view.scipy_separable = nb::cast<bool>(tuple[2]);
            slot.owner = std::move(offsets);
            ++plan_count;
        }

        bindings::revalidate_array(input, in_dtype, in_shape, in_ndim, true, true, false, true, "morphology input changed");
        bindings::revalidate_array(target, out_dtype, in_shape, in_ndim, direct, direct, true, true, "morphology output changed");
        if (!direct) bindings::revalidate_array(buffer, out_dtype, in_shape, in_ndim, true, true, true, true, "morphology buffer changed");
        if (!out_none && spans_overlap(input, buffer)) throw nb::value_error("morphology buffer overlaps input");

        const bool buffer_owned = bindings::is_owned_contiguous_root(buffer);
        slimcv::detail::MorphologyFootprintView small_views[kSmallPlans];
        std::vector<slimcv::detail::MorphologyFootprintView> heap_views;
        if (plan_count > kSmallPlans) heap_views.resize(plan_count);
        auto* views_ptr = plan_count <= kSmallPlans ? small_views : heap_views.data();
        for (std::size_t k = 0; k < plan_count; ++k) {
            const auto& slot = plans_buf[k];
            const auto& ow = slot.owner;
            const auto ow_dt = ow.dtype();
            if (ow.ndim() != 2 || ow.shape(0) != slot.shape[0] || ow.shape(1) != slot.shape[1] ||
                ow.data() != slot.data || !bindings::is_aligned_c(ow) ||
                !bindings::identical_or_native_typenum(ow_dt, dtype_i64))
                throw nb::value_error("morphology footprint changed");
            const bool ow_owned = bindings::is_owned_contiguous_root(ow);
            if (!ow_owned) check_array_storage_with_buffers(ow);
            if ((!out_none || !ow_owned || !buffer_owned) && spans_overlap(ow, buffer))
                throw nb::value_error("morphology footprint overlaps output");
            views_ptr[k] = slot.view;
        }

        const auto* in_ptr = input.data();
        auto* buf_ptr = buffer.mutable_data();
        const auto count = std::size_t(input.size());
        slimcv::MorphologyInfo info;
        {
            bindings::optional_gil_release release(count >= 4096);
            info = slimcv::detail::morphology_raw_into(
                in_ptr, buf_ptr, in_type, out_type, sizes, std::size_t(in_ndim),
                views_ptr, plan_count,
                static_cast<slimcv::MorphologyOp>(operation),
                static_cast<slimcv::MorphologyMode>(mode), cval);
        }
        if (!info.unsupported_nan && !direct) target.attr("__setitem__")(nb::ellipsis(), buffer);
        return nb::make_tuple(std::move(target), info.unsupported_nan, info.invalid_subtract, info.overflow_subtract);
    });

    m.def("morphology_default_2d", [](bindings::array image, bool erode, int mode) -> nb::object {
        if (!bindings::is_exact_ndarray(image) || image.ndim() != 2 ||
            !bindings::is_aligned_c(image))
            return nb::none();
        const auto in_dtype = image.dtype();
        if (!bindings::is_native_byteorder(in_dtype)) return nb::none();
        if (mode != 0 && mode != 2) return nb::none();
        slimcv::PixelType in_type;
        try {
            in_type = pixel_type(in_dtype);
        } catch (const nb::builtin_exception&) {
            return nb::none();
        }
        check_array_storage_with_buffers(image);
        const Py_ssize_t in_shape[]{image.shape(0), image.shape(1)};
        bindings::array target = bindings::empty_c_array(in_dtype, in_shape, 2);
        bindings::revalidate_array(image, in_dtype, in_shape, 2, true, true, false, true, "morphology input changed");
        const auto* in_ptr = image.data();
        auto* out_ptr = target.mutable_data();
        const auto rows = static_cast<std::size_t>(in_shape[0]);
        const auto cols = static_cast<std::size_t>(in_shape[1]);
        bool ok = false;
        {
            bindings::optional_gil_release release(rows * cols >= 4096);
            ok = slimcv::detail::morphology_default_2d_into(
                in_ptr, out_ptr, in_type, rows, cols, erode,
                static_cast<slimcv::MorphologyMode>(mode));
        }
        if (!ok) return nb::none();
        return target;
    }, nb::arg("image"), nb::arg("erode"), nb::arg("mode") = 0);

    m.def("threshold_otsu_result", [](bindings::array image) {
        bool constant = false;
        const auto result = otsu(image, &constant);
        return nb::make_tuple(result, constant);
    });

    m.def("gray2rgb", [](bindings::array image) -> bindings::array {
        check_array_storage_with_buffers(image);
        bindings::check_image_shape(image, false);
        auto make = [&](auto dummy) -> bindings::array {
            using T = decltype(dummy);
            auto input = bindings::array_t<T, bindings::array::c_style>::ensure(image);
            if (!input) throw nb::type_error("unable to make gray2rgb input contiguous");
            if (!bindings::is_aligned(input))
                input = bindings::copy_array(input);
            const Py_ssize_t out_shape[]{input.shape(0), input.shape(1), Py_ssize_t{3}};
            auto output = bindings::empty_c_array<T>(out_shape);
            bindings::revalidate_array(input, bindings::dtype::of<T>(), out_shape, 2, true, true, false, true, "gray2rgb input changed during allocation");
            const auto* p = input.data();
            auto* out = output.mutable_data();
            const auto h = static_cast<std::size_t>(out_shape[0]);
            const auto w = static_cast<std::size_t>(out_shape[1]);
            {
                bindings::optional_gil_release release(h * w >= 4096);
                slimcv::gray2rgb_into(p, out, h, w);
            }
            return output;
        };
        switch (bindings::equivalent_real_typenum(image)) {
            case NPY_FLOAT: return make(float{});
            case NPY_DOUBLE: return make(double{});
            case NPY_UINT8: return make(std::uint8_t{});
        }
        throw nb::type_error("supported dtypes are uint8, float32, and float64");
    }, nb::arg("image"));

    m.def("threshold_mean", [](bindings::array image) {
        check_array_storage_with_buffers(image);
        bindings::check_image_shape(image, false);
        auto mean = [&](auto dummy) {
            using T = decltype(dummy);
            auto a = bindings::array_t<T, bindings::array::c_style>::ensure(image);
            if (!a) throw nb::type_error("unable to make threshold_mean input contiguous");
            if (!bindings::is_aligned(a))
                a = bindings::copy_array(a);
            const auto* p = a.data();
            const auto h = static_cast<std::size_t>(a.shape(0));
            const auto w = static_cast<std::size_t>(a.shape(1));
            nb::gil_scoped_release release;
            return slimcv::threshold_mean(p, h, w);
        };
        switch (bindings::equivalent_real_typenum(image)) {
            case NPY_FLOAT: return mean(float{});
            case NPY_DOUBLE: return mean(double{});
            case NPY_UINT8: return mean(std::uint8_t{});
        }
        throw nb::type_error("supported dtypes are uint8, float32, and float64");
    }, nb::arg("image"));

    m.def("set_num_threads", &slimcv::set_num_threads, nb::arg("count"),
          "Set the process-wide worker limit for all algorithms. Default is 1 (serial); use >1 to enable parallel work. SIMD is independent.");
    m.def("get_num_threads", &slimcv::get_num_threads, "Return the process-wide configured worker limit.");
    // The same compile-time worker-policy fact used by standalone fixtures;
    // public tests must observe the sole production core, not a private shim.
#ifdef _OPENMP
    m.attr("has_openmp") = true;
#else
    m.attr("has_openmp") = false;
#endif
    m.def("has_avx2", &slimcv::has_avx2);

    m.def("rgb2gray", [](bindings::array image) {
        bindings::check_image_shape(image, true);
        return dispatch(image, [](const auto* p, auto* out, auto h, auto w) {
            slimcv::rgb2gray_into(p, out, h, w);
        });
    }, nb::arg("image"));

    m.def("gaussian_nd", [](bindings::array image, nb::list kernels, const std::vector<std::size_t>& axes,
            const std::vector<int>& modes, double cval, bool preserve, bindings::dtype output_dtype) {
        auto input = bindings::prepare_aligned_c_array(image, true, "unable to make gaussian_nd input contiguous");
        const auto in_dtype = input.dtype();
        const auto source = pixel_type(in_dtype);
        const auto target = pixel_type(output_dtype);
        if (target != slimcv::PixelType::float32 && target != slimcv::PixelType::float64)
            throw nb::type_error("floating Gaussian output required");
        if (axes.size() != std::size_t(kernels.size()) || modes.size() != axes.size())
            throw nb::value_error("one Gaussian kernel and mode per axis required");
        const auto ndim = input.ndim();
        if (ndim > bindings::numpy_max_rank) throw nb::value_error("gaussian_nd rank exceeds maximum");
        Py_ssize_t in_dims[bindings::numpy_max_rank]{};
        std::vector<std::size_t> shape;
        shape.reserve(std::size_t(ndim));
        for (Py_ssize_t axis = 0; axis < ndim; ++axis) {
            in_dims[axis] = input.shape(axis);
            shape.push_back(std::size_t(in_dims[axis]));
        }
        const bindings::ValidatedView input_view(
            input, in_dtype, "gaussian_nd input changed during allocation",
            {.match_strides = true, .match_data = true});
        const auto kernel_tuple = bindings::snapshot_sequence_tuple(
            kernels, "one-dimensional Gaussian coefficients required");
        if (std::size_t(kernel_tuple.size()) != axes.size())
            throw nb::value_error("one Gaussian kernel and mode per axis required");
        std::vector<slimcv::GaussianPass> passes;
        passes.reserve(axes.size());
        for (std::size_t j = 0; j < axes.size(); ++j) {
            auto coefficients = bindings::array::ensure(kernel_tuple[j]);
            if (!coefficients) throw nb::type_error("one-dimensional Gaussian coefficients required");
            check_array_storage_with_buffers(coefficients);
            auto weights = bindings::array_t<double, bindings::array::c_style | bindings::array::forcecast>::ensure(coefficients);
            if (!weights || weights.ndim() != 1) throw nb::type_error("one-dimensional Gaussian coefficients required");
            slimcv::GaussianPass pass;
            pass.axis = axes[j];
            pass.border = static_cast<slimcv::GaussianBorder>(modes[j]);
            pass.cval = cval;
            pass.weights.resize(std::size_t(weights.size()));
            if (weights.size()) std::memcpy(pass.weights.data(), weights.data(), std::size_t(weights.size()) * sizeof(double));
            passes.push_back(std::move(pass));
        }
        auto result = bindings::empty_c_array(output_dtype, in_dims, int(ndim));
        const bindings::ValidatedView result_view(
            result, output_dtype, "gaussian_nd output changed during allocation",
            {.writeable = true, .allow_buffers = false});
        const auto count = std::size_t(input.size());
        const auto info = bindings::ValidatedView::with_optional_gil_released<const std::byte, std::byte>(
            count >= 4096,
            [&](auto in_bytes, auto out_bytes) {
                return slimcv::gaussian_nd_into(
                    in_bytes.data(), out_bytes.data(), source, target, shape, passes, preserve);
            },
            input_view, result_view);
        const unsigned flags = unsigned(info.floating_overflow) | (unsigned(info.floating_underflow) << 1) | (unsigned(info.invalid_float_cast) << 2);
        return nb::make_tuple(std::move(result), flags);
    });

    m.def("gaussian_nd", [](bindings::array image, bindings::array weights, int border_code,
            double cval, bool preserve, bool out_is_f32) {
        const bool fast_in = bindings::is_aligned_c(image);
        auto input = fast_in ? image : bindings::prepare_aligned_c_array(image, true, "unable to make gaussian_nd input contiguous");
        if (fast_in) check_array_storage_with_buffers(input);
        const auto in_dtype = input.dtype();
        const auto source = pixel_type(in_dtype);
        const auto target = out_is_f32 ? slimcv::PixelType::float32 : slimcv::PixelType::float64;
        const auto ndim = input.ndim();
        if (ndim > bindings::numpy_max_rank) throw nb::value_error("gaussian_nd rank exceeds maximum");

        Py_ssize_t in_dims[bindings::numpy_max_rank]{};
        std::size_t dims[bindings::numpy_max_rank]{};
        for (Py_ssize_t axis = 0; axis < ndim; ++axis) {
            in_dims[axis] = input.shape(axis);
            dims[axis] = std::size_t(in_dims[axis]);
        }
        const bindings::ValidatedView input_view(
            input, in_dtype, "gaussian_nd input changed during allocation",
            {.match_strides = true, .match_data = true});
        const auto count = std::size_t(input.size());

        static constexpr std::size_t kStackWeights = 256;
        double stack_w[kStackWeights];
        std::vector<double> heap_w;
        const double* w_ptr = nullptr;
        std::size_t w_len = 0;
        const auto border = static_cast<slimcv::GaussianBorder>(border_code);

        if (weights.size() > 0 && ndim > 0) {
            if (border_code < 0 || border_code > 4) throw nb::value_error("invalid border mode");
            const bool fast_w = bindings::is_aligned_c(weights) && weights.ndim() == 1 &&
                weights.dtype().num() == bindings::dtype::num_of<double>() && bindings::is_native_byteorder(weights.dtype());
            auto w = fast_w
                ? nb::borrow<bindings::array_t<double, bindings::array::c_style>>(weights)
                : bindings::prepare_aligned_typed_c_array<double>(weights, true, "one-dimensional Gaussian coefficients required");
            if (fast_w) check_array_storage_with_buffers(w);
            if (w.ndim() != 1) throw nb::type_error("one-dimensional Gaussian coefficients required");
            w_len = std::size_t(w.size());
            double* dst_w = stack_w;
            if (w_len > kStackWeights) {
                heap_w.resize(w_len);
                dst_w = heap_w.data();
            }
            std::memcpy(dst_w, w.data(), w_len * sizeof(double));
            w_ptr = dst_w;
        } else if (weights.ndim() != 1) {
            throw nb::type_error("one-dimensional Gaussian coefficients required");
        }

        const auto output_dtype = out_is_f32 ? bindings::dtype::of<float>() : bindings::dtype::of<double>();
        auto result = bindings::empty_c_array(output_dtype, in_dims, int(ndim));
        const bindings::ValidatedView result_view(
            result, output_dtype, "gaussian_nd output changed during allocation",
            {.writeable = true, .allow_buffers = false});
        const auto info = bindings::ValidatedView::with_optional_gil_released<const std::byte, std::byte>(
            count >= 4096,
            [&](auto in_bytes, auto out_bytes) {
                return slimcv::gaussian_nd_uniform_into(
                    in_bytes.data(), out_bytes.data(), source, target, dims, std::size_t(ndim),
                    w_ptr, w_len, border, cval, preserve);
            },
            input_view, result_view);
        const unsigned flags = unsigned(info.floating_overflow) | (unsigned(info.floating_underflow) << 1) | (unsigned(info.invalid_float_cast) << 2);
        return nb::make_tuple(std::move(result), flags);
    });

    m.def("gaussian", [](bindings::array image, double sigma, const std::string& mode, bool preserve_range, double truncate) {
        bindings::check_image_shape(image, false);
        slimcv::Border border;
        if (mode == "nearest") border = slimcv::Border::nearest;
        else if (mode == "reflect") border = slimcv::Border::reflect;
        else throw nb::value_error("supported modes are nearest and reflect");
        return dispatch(image, [=](const auto* p, auto* out, auto h, auto w) {
            using Input = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
            if constexpr (std::is_same_v<Input, std::uint8_t>)
                slimcv::gaussian_into(p, out, h, w, sigma, border, truncate, preserve_range);
            else
                slimcv::gaussian_into(p, out, h, w, sigma, border, truncate);
        });
    }, nb::arg("image"), nb::arg("sigma") = 1.0, nb::kw_only(), nb::arg("mode") = "nearest",
       nb::arg("preserve_range") = false, nb::arg("truncate") = 4.0);

    m.def("sobel", [](bindings::array image) {
        bindings::check_image_shape(image, false);
        return dispatch(image, [](const auto* p, auto* out, auto h, auto w) {
            slimcv::detail::sobel_2d_into(p, out, h, w);
        });
    }, nb::arg("image"));

    m.def("threshold_otsu", [](bindings::array image) {
        return otsu(image);
    }, nb::arg("image"));

    m.def("_make_sobel_fastcall", [](nb::object orig) {
        static PyMethodDef def = {
            "sobel", keyword_method(sobel_fastcall), METH_FASTCALL | METH_KEYWORDS,
            "sobel($module, /, image, mask=None, *, axis=None, mode='reflect', cval=0.0)\n--\n\n"};
        auto state = nb::make_tuple(
            std::move(orig), bindings::dtype::of<std::uint8_t>(),
            bindings::dtype::of<float>(), bindings::dtype::of<double>());
        auto origin = nb::str("slimcv.filters");
        auto fn = nb::steal<nb::object>(PyCFunction_NewEx(&def, state.ptr(), origin.ptr()));
        if (!fn) throw nb::python_error();
        return fn;
    });

    m.def("_make_rgb2gray_fastcall", [](nb::object orig) {
        static PyMethodDef def = {
            "rgb2gray", keyword_method(rgb2gray_fastcall), METH_FASTCALL | METH_KEYWORDS,
            "rgb2gray($module, /, rgb, *, channel_axis=-1)\n--\n\n"};
        auto state = nb::make_tuple(
            std::move(orig), bindings::dtype::of<std::uint8_t>(),
            bindings::dtype::of<float>(), bindings::dtype::of<double>());
        auto origin = nb::str("slimcv.color");
        auto fn = nb::steal<nb::object>(PyCFunction_NewEx(&def, state.ptr(), origin.ptr()));
        if (!fn) throw nb::python_error();
        return fn;
    });

    m.def("_make_morphology_2d_fastcall", [](nb::object orig, bool erode) {
        static PyMethodDef erosion_def = {
            "erosion", keyword_method(morphology_fastcall<true>), METH_FASTCALL | METH_KEYWORDS,
            "erosion($module, /, image, footprint=None, out=None, *, mode='reflect', cval=0.0)\n--\n\n"};
        static PyMethodDef dilation_def = {
            "dilation", keyword_method(morphology_fastcall<false>), METH_FASTCALL | METH_KEYWORDS,
            "dilation($module, /, image, footprint=None, out=None, *, mode='reflect', cval=0.0)\n--\n\n"};
        auto state = nb::make_tuple(
            std::move(orig),
            bindings::dtype::of<std::uint8_t>(), bindings::dtype::of<double>(), bindings::dtype::of<float>(),
            bindings::dtype::of<std::uint16_t>(), bindings::dtype::of<bool>(), bindings::dtype::of<std::int8_t>(),
            bindings::dtype::of<std::int16_t>(), bindings::dtype::of<std::uint32_t>(), bindings::dtype::of<std::int32_t>(),
            bindings::dtype::of<std::uint64_t>(), bindings::dtype::of<std::int64_t>());
        auto origin = nb::str("slimcv.morphology");
        auto fn = nb::steal<nb::object>(
            PyCFunction_NewEx(erode ? &erosion_def : &dilation_def, state.ptr(), origin.ptr()));
        if (!fn) throw nb::python_error();
        return fn;
    });

    wrap_module_functions_as_builtins(m);

    // Native nanobind API submodules (registered incrementally across Waves 1-3)
    m.attr("_morphology_kernel") = m.attr("morphology");
    bind_api_morphology(m);
    bind_api_filters(m);
    bind_api_measure(m);
    bind_api_util(m);
    bind_api_exposure(m);
    bind_api_registration(m);
    bind_api_draw(m);
    bind_api_data(m);
    bind_api_metrics(m);
    bind_api_color(m);
    bind_api_transform(m);
    bind_api_feature(m);
    bind_api_segmentation(m);
    bind_api_restoration(m);
    bind_api_graph(m);
}
