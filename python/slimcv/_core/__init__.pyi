from typing import Any

import numpy

from slimcv._core import (
    color as color,
    data as data,
    draw as draw,
    exposure as exposure,
    feature as feature,
    filters as filters,
    graph as graph,
    measure as measure,
    metrics as metrics,
    morphology as morphology,
    registration as registration,
    restoration as restoration,
    segmentation as segmentation,
    transform as transform,
    util as util
)


def gabor_kernel_accurate(*args, **kwargs) -> Any:
    """
    gabor_kernel_accurate(arg0: int, arg1: int, arg2: float, arg3: float, arg4: float, arg5: float, arg6: float, arg7: float, arg8: float, arg9: bool, /) -> numpy.ndarray
    """

def gabor_filter(*args, **kwargs) -> Any:
    """
    gabor_filter(image: numpy.ndarray, kernel: numpy.ndarray, border: int, cval: float, zero_stride_collision: bool = False) -> tuple
    """

def symmetric_eigenvalues(*args, **kwargs) -> Any:
    """symmetric_eigenvalues(arg0: object | None, arg1: bool, /) -> object"""

def structure_tensor(*args, **kwargs) -> Any:
    """
    structure_tensor(arg0: numpy.ndarray, arg1: list, arg2: collections.abc.Sequence[int], arg3: collections.abc.Sequence[int], arg4: float, arg5: bool, /) -> object
    """

def corner_response(*args, **kwargs) -> Any:
    """
    corner_response(arg0: list, arg1: int, arg2: float, arg3: bool, /) -> object
    """

def kitchen_rosenfeld(*args, **kwargs) -> Any:
    """
    kitchen_rosenfeld(arg0: numpy.ndarray, arg1: collections.abc.Sequence[int], arg2: float, /) -> object
    """

def hessian_matrix(*args, **kwargs) -> Any:
    """
    hessian_matrix(arg0: numpy.ndarray, arg1: list, arg2: float, arg3: bool, arg4: bool, /) -> object
    """

def shape_index(*args, **kwargs) -> Any:
    """shape_index(arg: list, /) -> object"""

def hessian_det_approx(*args, **kwargs) -> Any:
    """hessian_det_approx(arg0: numpy.ndarray, arg1: int, /) -> object"""

def hessian_det_fields(*args, **kwargs) -> Any:
    """hessian_det_fields(arg: list, /) -> object"""

def ridge_prepare(*args, **kwargs) -> Any:
    """ridge_prepare(arg0: numpy.ndarray, arg1: bool, /) -> numpy.ndarray"""

def sato_accumulate(*args, **kwargs) -> Any:
    """
    sato_accumulate(fields: list, previous: object | None, dtype: numpy.dtype, factor: float, value_single: bool) -> object
    """

def frangi_float_exp_uses_numpy(*args, **kwargs) -> Any:
    """frangi_float_exp_uses_numpy() -> bool"""

def frangi_has_fma(*args, **kwargs) -> Any:
    """frangi_has_fma() -> bool"""

def frangi_exp_values_portable(*args, **kwargs) -> Any:
    """frangi_exp_values_portable(arg: numpy.ndarray, /) -> numpy.ndarray"""

def frangi_exp_values_double(*args, **kwargs) -> Any:
    """frangi_exp_values_double(arg: numpy.ndarray, /) -> numpy.ndarray"""

def frangi_exp_values_cpp(*args, **kwargs) -> Any:
    """frangi_exp_values_cpp(arg: numpy.ndarray, /) -> numpy.ndarray"""

def frangi_exp_values(*args, **kwargs) -> Any:
    """frangi_exp_values(arg: numpy.ndarray, /) -> numpy.ndarray"""

def frangi_accumulate(*args, **kwargs) -> Any:
    """
    frangi_accumulate(arg0: list, arg1: object | None, arg2: numpy.dtype, arg3: float, arg4: float, arg5: object | None, arg6: bool, arg7: bool, arg8: bool, arg9: bool, /) -> object
    """

def ridge_hessian_finish(*args, **kwargs) -> Any:
    """ridge_hessian_finish(arg: numpy.ndarray, /) -> numpy.ndarray"""

def meijering_accumulate(*args, **kwargs) -> Any:
    """
    meijering_accumulate(fields: list, previous: object | None, dtype: numpy.dtype, alpha: float) -> object
    """

def resize_half_identity(*args, **kwargs) -> Any:
    """
    resize_half_identity(arg0: numpy.ndarray, arg1: bool, arg2: int, /) -> tuple
    """

def resize_range(*args, **kwargs) -> Any:
    """resize_range(arg: numpy.ndarray, /) -> tuple"""

def resize_clip(*args, **kwargs) -> Any:
    """
    resize_clip(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: numpy.ndarray, arg3: int, /) -> numpy.ndarray
    """

def resize_gaussian_raw(*args, **kwargs) -> Any:
    """
    resize_gaussian_raw(arg0: numpy.ndarray, arg1: list, arg2: collections.abc.Sequence[int], arg3: collections.abc.Sequence[int], arg4: float, /) -> numpy.ndarray
    """

def resize_zoom(*args, **kwargs) -> Any:
    """
    resize_zoom(arg0: numpy.ndarray, arg1: collections.abc.Sequence[int], arg2: int, arg3: int, arg4: float, arg5: bool, arg6: bool, arg7: bool, /) -> numpy.ndarray
    """

def resize_zoom_typed(*args, **kwargs) -> Any:
    """
    resize_zoom_typed(arg0: numpy.ndarray, arg1: collections.abc.Sequence[int], arg2: int, arg3: int, arg4: float, arg5: bool, arg6: bool, arg7: bool, /) -> numpy.ndarray
    """

def metrics_fast_reduce(*args, **kwargs) -> Any:
    """
    metrics_fast_reduce(first: numpy.ndarray, second: numpy.ndarray, single: bool, normalization: int, raw_range: bool, capture_underflow: bool) -> tuple[float, float, float, float, bool]
    """

def metrics_reduce(*args, **kwargs) -> Any:
    """
    metrics_reduce(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: bool, arg3: int, arg4: bool, arg5: bool, /) -> dict
    """

def metrics_stage(*args, **kwargs) -> Any:
    """
    metrics_stage(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: bool, arg3: int, /) -> tuple
    """

def metrics_stage_sum(*args, **kwargs) -> Any:
    """metrics_stage_sum(arg0: numpy.ndarray, arg1: bool, /) -> tuple"""

def metrics_stage_extremum(*args, **kwargs) -> Any:
    """metrics_stage_extremum(arg0: numpy.ndarray, arg1: bool, /) -> object"""

def metrics_raw_range(*args, **kwargs) -> Any:
    """metrics_raw_range(arg: numpy.ndarray, /) -> tuple"""

def structural_similarity_score(*args, **kwargs) -> Any:
    """
    structural_similarity_score(left: numpy.ndarray, right: numpy.ndarray, window: int, data_range: float, use_sample_covariance: bool) -> object
    """

def local_extrema_integer_mask(*args, **kwargs) -> Any:
    """
    local_extrema_integer_mask(image: numpy.ndarray, minima: bool, connectivity: int, allow_borders: bool) -> numpy.ndarray
    """

class GoldenAngleState:
    @property
    def first(self) -> int: ...

    @property
    def worker_budget(self) -> int: ...

    @property
    def remaining_indices(self) -> list[int]: ...

class HaarDrawing:
    @property
    def size(self) -> int: ...

def haar_coordinates(*args, **kwargs) -> Any:
    """
    haar_coordinates(arg0: int, arg1: int, arg2: object | None, arg3: tuple, /) -> tuple
    """

def haar_generated_values(*args, **kwargs) -> Any:
    """
    haar_generated_values(arg0: numpy.ndarray, arg1: object | None, /) -> numpy.ndarray
    """

def haar_selected_values(*args, **kwargs) -> Any:
    """
    haar_selected_values(arg0: numpy.ndarray, arg1: object | None, arg2: object | None, /) -> numpy.ndarray
    """

def find_contours_finite(*args, **kwargs) -> Any:
    """
    find_contours_finite(image: object | None, level: object | None, fully_connected: object | None, positive_orientation: object | None, mask: object | None) -> object
    """

def random_noise_round_to_nearest(*args, **kwargs) -> Any:
    """random_noise_round_to_nearest() -> bool"""

def random_noise_apply_normal(*args, **kwargs) -> Any:
    """
    random_noise_apply_normal(image: numpy.ndarray, noise: numpy.ndarray, speckle: bool) -> numpy.ndarray
    """

def random_noise_apply_impulse(*args, **kwargs) -> Any:
    """
    random_noise_apply_impulse(image: numpy.ndarray, flipped: object | None, salted: object | None, amount: float, salt_ratio: float, low: float) -> numpy.ndarray
    """

def random_shapes_paint(*args, **kwargs) -> Any:
    """
    random_shapes_paint(image: numpy.ndarray, occupied: numpy.ndarray, rows: numpy.ndarray, columns: numpy.ndarray, color: numpy.ndarray, allow_overlap: bool) -> bool
    """

def match_descriptors_bool(*args, **kwargs) -> Any:
    """
    match_descriptors_bool(left: object | None, right: object | None, max_distance: float, cross_check: bool, max_ratio: float) -> object
    """

def thin_binary(*args, **kwargs) -> Any:
    """thin_binary(image: object | None, max_iterations: int) -> object"""

def skeletonize_zhang(*args, **kwargs) -> Any:
    """
    skeletonize_zhang(image: object | None, method: object | None) -> object
    """

def hough_circle_accumulate(*args, **kwargs) -> Any:
    """
    hough_circle_accumulate(image: numpy.ndarray, radii: collections.abc.Sequence[int], normalize: bool, full_output: bool) -> object
    """

def hough_line_peak_indices(*args, **kwargs) -> Any:
    """
    hough_line_peak_indices(hspace: numpy.ndarray, angles: numpy.ndarray, dists: numpy.ndarray, min_distance: int, min_angle: int, threshold: float | None) -> object
    """

def convex_hull_image_binary(*args, **kwargs) -> Any:
    """
    convex_hull_image_binary(image: object | None, offset: bool, borders: bool) -> object
    """

def convex_hull_object_binary(*args, **kwargs) -> Any:
    """
    convex_hull_object_binary(image: object | None, connectivity: int) -> object
    """

def hough_circle_peak_check_radii(*args, **kwargs) -> Any:
    """hough_circle_peak_check_radii(radii: numpy.ndarray) -> None"""

def hough_circle_peak_indices(*args, **kwargs) -> Any:
    """
    hough_circle_peak_indices(votes: numpy.ndarray, min_xdistance: int, min_ydistance: int, threshold: float | None) -> object
    """

def hough_ellipse_bounded(*args, **kwargs) -> Any:
    """
    hough_ellipse_bounded(image: numpy.ndarray, threshold: int, accuracy: float, min_size: int, max_size: int | None) -> object
    """

def probabilistic_hough_foreground(*args, **kwargs) -> Any:
    """probabilistic_hough_foreground(image: numpy.ndarray) -> object"""

def probabilistic_hough_check_theta(*args, **kwargs) -> Any:
    """probabilistic_hough_check_theta(theta: numpy.ndarray) -> None"""

def probabilistic_hough_line_ordered(*args, **kwargs) -> Any:
    """
    probabilistic_hough_line_ordered(image: numpy.ndarray, cosines: numpy.ndarray, sines: numpy.ndarray, permutation: numpy.ndarray, threshold: int, line_length: int, line_gap: int) -> list
    """

def medial_axis_prepare(*args, **kwargs) -> Any:
    """
    medial_axis_prepare(image: object | None, mask: object | None) -> object
    """

def medial_axis_ordered(*args, **kwargs) -> Any:
    """
    medial_axis_ordered(prepared: object | None, distance: object | None, priorities: object | None) -> numpy.ndarray
    """

def hough_line_check_theta(*args, **kwargs) -> Any:
    """hough_line_check_theta(theta: numpy.ndarray) -> None"""

def hough_line_accumulate(*args, **kwargs) -> Any:
    """
    hough_line_accumulate(image: numpy.ndarray, theta: numpy.ndarray) -> numpy.ndarray
    """

def denoise_bilateral_constant(*args, **kwargs) -> Any:
    """
    denoise_bilateral_constant(image: numpy.ndarray, maximum: float, window: int, cval: float, color_lut: numpy.ndarray, spatial_lut: numpy.ndarray) -> object
    """

def regionprops_table_default(*args, **kwargs) -> Any:
    """regionprops_table_default(label_image: object | None) -> object"""

def isotropic_morphology_mask(*args, **kwargs) -> Any:
    """
    isotropic_morphology_mask(image: numpy.ndarray, radius: float, spacing: collections.abc.Sequence[float], operation: int, out: object | None = None) -> object
    """

def corner_moravec_u8(*args, **kwargs) -> Any:
    """
    corner_moravec_u8(image: object | None, window_size: object | None) -> object
    """

def pearson_f64(*args, **kwargs) -> Any:
    """
    pearson_f64(left: numpy.ndarray, right: numpy.ndarray, mask: object | None, beta_tail: collections.abc.Callable) -> object
    """

def hausdorff_mask(*args, **kwargs) -> Any:
    """
    hausdorff_mask(image0: numpy.ndarray, image1: numpy.ndarray, mode: int) -> object
    """

def expand_labels_integer(*args, **kwargs) -> Any:
    """
    expand_labels_integer(label_image: numpy.ndarray, distance: float, spacing: collections.abc.Sequence[float]) -> object
    """

def nmi_validate_inputs(*args, **kwargs) -> Any:
    """
    nmi_validate_inputs(image0: numpy.ndarray, image1: numpy.ndarray, metadata: collections.abc.Sequence[float] = []) -> bool
    """

def nmi_prepare(*args, **kwargs) -> Any:
    """nmi_prepare(image0: numpy.ndarray, image1: numpy.ndarray) -> tuple"""

def nmi_statistics(*args, **kwargs) -> Any:
    """
    nmi_statistics(image0: numpy.ndarray, image1: numpy.ndarray, edges0: collections.abc.Sequence[float], edges1: collections.abc.Sequence[float], widths0: collections.abc.Sequence[float], widths1: collections.abc.Sequence[float], diagnostics: bool = False) -> object
    """

h_extrema_interface: str = 'h-extrema-integer-v1'

h_extrema_integer_widths: tuple = (8, 16, 32, 64)

h_extrema_full_API: bool = False

def h_extrema_validate_metadata(*args, **kwargs) -> Any:
    """h_extrema_validate_metadata(image: numpy.ndarray) -> int"""

def h_extrema_counts(*args, **kwargs) -> Any:
    """h_extrema_counts(reset: bool = False) -> dict"""

def h_extrema_integer_range(*args, **kwargs) -> Any:
    """h_extrema_integer_range(image: numpy.ndarray) -> int"""

def h_extrema_integer_seed(*args, **kwargs) -> Any:
    """
    h_extrema_integer_seed(image: numpy.ndarray, height: object | None, method: object | None) -> tuple
    """

def h_extrema_integer_mask(*args, **kwargs) -> Any:
    """
    h_extrema_integer_mask(image: numpy.ndarray, reconstructed: numpy.ndarray, height: object | None, method: object | None) -> tuple
    """

h_extrema_real_interface: str = 'h-extrema-real-v1'

def h_extrema_real_counts(*args, **kwargs) -> Any:
    """h_extrema_real_counts(reset: bool = False) -> dict"""

def h_extrema_real_mask(*args, **kwargs) -> Any:
    """
    h_extrema_real_mask(image: numpy.ndarray, reconstructed: numpy.ndarray, height: object | None, method: object | None) -> object
    """

def footprint_rectangle_numeric_into(*args, **kwargs) -> Any:
    """footprint_rectangle_numeric_into(arg: numpy.ndarray, /) -> None"""

def footprint_dense_into(*args, **kwargs) -> Any:
    """
    footprint_dense_into(output: numpy.ndarray, axis: numpy.ndarray, kind: int, limit: float, zero: numpy.ndarray, one: numpy.ndarray) -> None
    """

def footprint_sphere_counts(*args, **kwargs) -> Any:
    """
    footprint_sphere_counts(arg0: int, arg1: int, /) -> std::array<unsigned char,3>
    """

def footprint_cross_costs(*args, **kwargs) -> Any:
    """footprint_cross_costs(costs: numpy.ndarray, limit: float) -> tuple"""

def footprint_cross_sums(*args, **kwargs) -> Any:
    """footprint_cross_sums(sums: numpy.ndarray, height: int) -> tuple"""

def footprint_element_into(*args, **kwargs) -> Any:
    """
    footprint_element_into(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: numpy.ndarray, arg3: int, arg4: int, arg5: int, arg6: int, arg7: int, arg8: int, /) -> None
    """

def footprint_pad(*args, **kwargs) -> Any:
    """
    footprint_pad(arg0: numpy.ndarray, arg1: collections.abc.Sequence[tuple[int, int]], /) -> numpy.ndarray
    """

footprint_shapes_interface: str = 'footprint-shapes-v1'

def footprint_shapes_check(*args, **kwargs) -> Any:
    """footprint_shapes_check(array: numpy.ndarray) -> None"""

def footprint_shapes_full_mask(*args, **kwargs) -> Any:
    """
    footprint_shapes_full_mask(arg: collections.abc.Sequence[int], /) -> numpy.ndarray
    """

def footprint_shapes_cross(*args, **kwargs) -> Any:
    """footprint_shapes_cross(arg0: int, arg1: int, /) -> numpy.ndarray"""

def footprint_shapes_ellipse(*args, **kwargs) -> Any:
    """
    footprint_shapes_ellipse(arg0: int, arg1: int, arg2: float, arg3: float, /) -> numpy.ndarray
    """

def footprint_shapes_hull(*args, **kwargs) -> Any:
    """footprint_shapes_hull(input: numpy.ndarray) -> numpy.ndarray"""

def footprint_shapes_l1(*args, **kwargs) -> Any:
    """
    footprint_shapes_l1(x: numpy.ndarray, y: numpy.ndarray, z: numpy.ndarray, radius: float, inclusive: bool = True) -> numpy.ndarray
    footprint_shapes_l1(radius: int) -> numpy.ndarray
    """

def footprint_shapes_atoms(*args, **kwargs) -> Any:
    """
    footprint_shapes_atoms(mask: numpy.ndarray, output: numpy.ndarray, zero: numpy.ndarray, one: numpy.ndarray) -> None
    """

def footprint_shapes_cross_plan(*args, **kwargs) -> Any:
    """footprint_shapes_cross_plan(sums: numpy.ndarray, height: int) -> list"""

def footprint_shapes_dilate(*args, **kwargs) -> Any:
    """
    footprint_shapes_dilate(image: numpy.ndarray, footprint: numpy.ndarray, output: numpy.ndarray) -> None
    """

class ColocalizationGuards:
    def __init__(self) -> None: ...

    def add(self, array: numpy.ndarray) -> None: ...

    def check(self) -> None: ...

colocalization_interface: str = 'colocalization-stages-v1'

def coloc_contiguous_intersection(*args, **kwargs) -> Any:
    """
    coloc_contiguous_intersection(arg0: object | None, arg1: object | None, /) -> object
    """

def coloc_contiguous_manders(*args, **kwargs) -> Any:
    """
    coloc_contiguous_manders(arg0: object | None, arg1: object | None, arg2: int, arg3: int, arg4: bool, /) -> object
    """

def coloc_dense_intersection(*args, **kwargs) -> Any:
    """
    coloc_dense_intersection(image0: numpy.ndarray, image1: numpy.ndarray, mask: object | None) -> object
    """

def coloc_dense_manders_coloc(*args, **kwargs) -> Any:
    """
    coloc_dense_manders_coloc(image0: numpy.ndarray, image1: numpy.ndarray, mask: object | None, profile: int, buffer_elements: int) -> object
    """

def coloc_dense_manders_overlap(*args, **kwargs) -> Any:
    """
    coloc_dense_manders_overlap(image0: numpy.ndarray, image1: numpy.ndarray, mask: object | None, profile: int, buffer_elements: int) -> object
    """

def coloc_binary(*args, **kwargs) -> Any:
    """
    coloc_binary(guards: slimcv._core.ColocalizationGuards, array: numpy.ndarray) -> object
    """

def coloc_count(*args, **kwargs) -> Any:
    """
    coloc_count(guards: slimcv._core.ColocalizationGuards, array: numpy.ndarray) -> int
    """

def coloc_joint_count(*args, **kwargs) -> Any:
    """
    coloc_joint_count(guards: slimcv._core.ColocalizationGuards, image0: numpy.ndarray, image1: numpy.ndarray) -> int
    """

def coloc_min_negative(*args, **kwargs) -> Any:
    """
    coloc_min_negative(guards: slimcv._core.ColocalizationGuards, array: numpy.ndarray) -> object
    """

def coloc_gather(*args, **kwargs) -> Any:
    """
    coloc_gather(guards: slimcv._core.ColocalizationGuards, array: numpy.ndarray, mask: numpy.ndarray) -> object
    """

def coloc_sum(*args, **kwargs) -> Any:
    """
    coloc_sum(guards: slimcv._core.ColocalizationGuards, array: numpy.ndarray, profile: int, buffer_elements: int) -> object
    """

def coloc_product_sum(*args, **kwargs) -> Any:
    """
    coloc_product_sum(guards: slimcv._core.ColocalizationGuards, image0: numpy.ndarray, image1: object | None, profile: int, buffer_elements: int) -> object
    """

def coloc_product(*args, **kwargs) -> Any:
    """
    coloc_product(guards: slimcv._core.ColocalizationGuards, image0: numpy.ndarray, image1: object | None = None) -> object
    """

def fft_check(*args, **kwargs) -> Any:
    """fft_check(array: numpy.ndarray) -> None"""

def fft_r2c(*args, **kwargs) -> Any:
    """
    fft_r2c(array: numpy.ndarray, axes: collections.abc.Sequence[int], workers: int) -> numpy.ndarray
    """

def fft_c2r(*args, **kwargs) -> Any:
    """
    fft_c2r(spectrum: numpy.ndarray, shape: collections.abc.Sequence[int], axes: collections.abc.Sequence[int], workers: int) -> numpy.ndarray
    """

def fft_c2c(*args, **kwargs) -> Any:
    """
    fft_c2c(array: numpy.ndarray, axes: collections.abc.Sequence[int], forward: bool, workers: int) -> numpy.ndarray
    """

def window_sample(*args, **kwargs) -> Any:
    """
    window_sample(window: numpy.ndarray, coordinates: numpy.ndarray, order: int, workers: int) -> numpy.ndarray
    """

def color_transform(*args, **kwargs) -> Any:
    """
    color_transform(image: numpy.ndarray, operation: int, capture_status: bool) -> tuple
    color_transform(image: numpy.ndarray, operation: int) -> numpy.ndarray
    """

def moments_coords_reduce(*args, **kwargs) -> Any:
    """moments_coords_reduce(powers: numpy.ndarray, workers: int) -> object"""

def inertia_eigvals(*args, **kwargs) -> Any:
    """inertia_eigvals(T: numpy.ndarray) -> object"""

def inertia_tensor(*args, **kwargs) -> Any:
    """
    inertia_tensor(diagonal: numpy.ndarray, mixed: numpy.ndarray, total: object | None, mass: object | None) -> object
    """

def moments_project(*args, **kwargs) -> Any:
    """
    moments_project(calc: numpy.ndarray, powers: numpy.ndarray, axis: int, workers: int) -> tuple
    """

def moments_normalize(*args, **kwargs) -> Any:
    """
    moments_normalize(mu: numpy.ndarray, float32_power: bool) -> object
    moments_normalize(numerator: object | None, denominator: object | None, dtype: str) -> tuple
    """

def moments_hu(*args, **kwargs) -> Any:
    """moments_hu(nu: numpy.ndarray) -> numpy.ndarray"""

def points_in_poly(*args, **kwargs) -> Any:
    """
    points_in_poly(x: numpy.ndarray, y: numpy.ndarray, vx: numpy.ndarray, vy: numpy.ndarray, workers: int) -> numpy.ndarray
    """

def grid_points_in_poly(*args, **kwargs) -> Any:
    """
    grid_points_in_poly(vx: numpy.ndarray, vy: numpy.ndarray, rows: int, columns: int, workers: int) -> numpy.ndarray
    """

def profile_coordinates(*args, **kwargs) -> Any:
    """
    profile_coordinates(rows: numpy.ndarray, cols: numpy.ndarray, width: int, row_width: float, col_width: float, workers: int) -> object
    """

def profile_sample(*args, **kwargs) -> Any:
    """
    profile_sample(image: numpy.ndarray, coordinates: numpy.ndarray, order: int, mode: str, cval: float, workers: int) -> object
    """

def uniform_filter1d(*args, **kwargs) -> Any:
    """
    uniform_filter1d(image: numpy.ndarray, axis: int, window: int, workers: int) -> object
    """

def compare_images(*args, **kwargs) -> Any:
    """
    compare_images(first: numpy.ndarray, second: numpy.ndarray, method: int, grid: collections.abc.Sequence[int], workers: int) -> object
    """

def level_set_checkerboard(*args, **kwargs) -> Any:
    """
    level_set_checkerboard(shape: tuple, square_size: int, workers: int) -> object
    """

def level_set_disk(*args, **kwargs) -> Any:
    """
    level_set_disk(shape: tuple, center: tuple, radius: float, workers: int) -> object
    """

def map_array_apply(*args, **kwargs) -> Any:
    """
    map_array_apply(indices: numpy.ndarray, output: numpy.ndarray, keys: numpy.ndarray, values: numpy.ndarray, workers: int) -> numpy.ndarray
    """

def label_points_apply(*args, **kwargs) -> Any:
    """
    label_points_apply(indices: tuple, shape: tuple, workers: int) -> object
    """

def unique_rows_apply(*args, **kwargs) -> Any:
    """unique_rows_apply(array: numpy.ndarray, workers: int) -> object"""

def regular_seeds_apply(*args, **kwargs) -> Any:
    """
    regular_seeds_apply(output: numpy.ndarray, grid: tuple, workers: int) -> bool
    """

def montage_apply(*args, **kwargs) -> Any:
    """
    montage_apply(input: numpy.ndarray, fill: numpy.ndarray, output: numpy.ndarray, grid: collections.abc.Sequence[int], workers: int) -> bool
    """

def ball_kernel_apply(*args, **kwargs) -> Any:
    """
    ball_kernel_apply(axes: tuple, radius: float, radius_squared: float, output: numpy.ndarray, workers: int) -> bool
    """

def ellipsoid_kernel_apply(*args, **kwargs) -> Any:
    """
    ellipsoid_kernel_apply(axes: tuple, semi_axes: numpy.ndarray, intensity: float, output: numpy.ndarray, workers: int) -> bool
    """

def approximate_polygon_apply(*args, **kwargs) -> Any:
    """
    approximate_polygon_apply(coordinates: numpy.ndarray, tolerance: float, keep: numpy.ndarray, distances: numpy.ndarray, workers: int, trig: collections.abc.Callable) -> bool
    """

def subdivide_polygon_apply(*args, **kwargs) -> Any:
    """
    subdivide_polygon_apply(coordinates: numpy.ndarray, degree: int, circular: bool, preserve_ends: bool, workers: int) -> object
    """

def draw_line(*args, **kwargs) -> Any:
    """draw_line(r0: int, c0: int, r1: int, c1: int, workers: int) -> object"""

def draw_rectangle(*args, **kwargs) -> Any:
    """
    draw_rectangle(top_left: numpy.ndarray, bottom_right: numpy.ndarray, workers: int) -> object
    """

def draw_ellipse(*args, **kwargs) -> Any:
    """
    draw_ellipse(bounding_shape: numpy.ndarray, shifted_center: numpy.ndarray, radii: numpy.ndarray, sin_alpha: float, cos_alpha: float, upper_left: numpy.ndarray, workers: int) -> object
    """

def draw_circle_perimeter(*args, **kwargs) -> Any:
    """
    draw_circle_perimeter(row: int, column: int, radius: int, method: int, shape: object | None, workers: int) -> object
    """

def draw_line_aa(*args, **kwargs) -> Any:
    """
    draw_line_aa(r0: int, c0: int, r1: int, c1: int, workers: int) -> object
    """

def regionprops_state_coords_scaled_local(*args, **kwargs) -> Any:
    """
    regionprops_state_coords_scaled_local(mask: object | None, workers: object | None) -> object
    """

def regionprops_state_coords_scaled_origin_into(*args, **kwargs) -> Any:
    """
    regionprops_state_coords_scaled_origin_into(indices: object | None, origin: object | None, mask_shape: object | None, workers: object | None) -> object
    """

def regionprops_state_coords_scaled_multiply_f64(*args, **kwargs) -> Any:
    """
    regionprops_state_coords_scaled_multiply_f64(absolute: object | None, spacing: object | None, workers: object | None) -> object
    """

def regionprops_state_coords_scaled_add_f64_into(*args, **kwargs) -> Any:
    """
    regionprops_state_coords_scaled_add_f64_into(scaled: object | None, offset: object | None, workers: object | None) -> object
    """

def regionprops_state_area_bbox_get(*args, **kwargs) -> Any:
    """regionprops_state_area_bbox_get(self: object | None) -> object"""

def regionprops_state_extent_get(*args, **kwargs) -> Any:
    """regionprops_state_extent_get(self: object | None) -> object"""

def regionprops_state_scaled_count_f64(*args, **kwargs) -> Any:
    """
    regionprops_state_scaled_count_f64(count: int, pixel_area: object | None) -> object
    """

def regionprops_state_extent_f64(*args, **kwargs) -> Any:
    """
    regionprops_state_extent_f64(area: object | None, bbox: object | None) -> object
    """

def regionprops_state_prepare(*args, **kwargs) -> Any:
    """
    regionprops_state_prepare(labels: numpy.ndarray, as_slices: bool = False) -> object
    """

def regionprops_state_image(*args, **kwargs) -> Any:
    """
    regionprops_state_image(state: slimcv._core._RegionPropsState, index: int, labels: numpy.ndarray, output: numpy.ndarray) -> object
    """

def regionprops_state_population(*args, **kwargs) -> Any:
    """regionprops_state_population(mask: numpy.ndarray) -> object"""

def regionprops_state_coords(*args, **kwargs) -> Any:
    """
    regionprops_state_coords(state: slimcv._core._RegionPropsState, index: int, labels: numpy.ndarray, mask: numpy.ndarray, output: numpy.ndarray) -> object
    """

def draw_circle_perimeter_aa(*args, **kwargs) -> Any:
    """
    draw_circle_perimeter_aa(row: int, column: int, radius: int, shape: object | None, workers: int) -> object
    """

def draw_line_nd(*args, **kwargs) -> Any:
    """
    draw_line_nd(start: object | None, stop: object | None, endpoint: bool, integer: bool, workers: int, scalar_modulo_native: bool) -> object
    """

def draw_ellipsoid(*args, **kwargs) -> Any:
    """
    draw_ellipsoid(axes: collections.abc.Sequence[float], spacing: collections.abc.Sequence[float], levelset: bool, workers: int) -> object
    """

def ellipse_perimeter_orientation(*args, **kwargs) -> Any:
    """ellipse_perimeter_orientation(value: object | None) -> float"""

def draw_ellipse_perimeter(*args, **kwargs) -> Any:
    """
    draw_ellipse_perimeter(row: int, column: int, row_radius: int, column_radius: int, orientation: float, shape: object | None, workers: int) -> object
    """

def draw_polygon_prepare(*args, **kwargs) -> Any:
    """
    draw_polygon_prepare(rows: numpy.ndarray, columns: numpy.ndarray, first: collections.abc.Sequence[int], last: collections.abc.Sequence[int], workers: int) -> object
    """

def draw_polygon_coords_into(*args, **kwargs) -> Any:
    """
    draw_polygon_coords_into(plan: slimcv._core._DrawPolygonPlan, rows: numpy.ndarray, columns: numpy.ndarray, workers: int) -> bool
    """

def draw_polygon_mask_into(*args, **kwargs) -> Any:
    """
    draw_polygon_mask_into(plan: slimcv._core._DrawPolygonPlan, output: numpy.ndarray, workers: int) -> bool
    """

def bezier_curve_weight(*args, **kwargs) -> Any:
    """bezier_curve_weight(value: object | None) -> float"""

def draw_bezier_curve(*args, **kwargs) -> Any:
    """
    draw_bezier_curve(r0: int, c0: int, r1: int, c1: int, r2: int, c2: int, weight: float, clipped: bool, height: float, width: float, workers: int) -> object
    """

def draw_set_color(*args, **kwargs) -> Any:
    """
    draw_set_color(image: numpy.ndarray, rows: numpy.ndarray, columns: numpy.ndarray, color: numpy.ndarray, alpha: numpy.ndarray, workers: int, integer_product: bool = False) -> bool
    """

def label_pair_check_storage(*args, **kwargs) -> Any:
    """label_pair_check_storage(array: numpy.ndarray) -> None"""

def label_pair_counts(*args, **kwargs) -> Any:
    """
    label_pair_counts(truth: numpy.ndarray, test: numpy.ndarray, ignored: numpy.ndarray, normalize: bool, workers: int = 0) -> object
    """

def label_pair_rand_terms(*args, **kwargs) -> Any:
    """
    label_pair_rand_terms(truth: numpy.ndarray, test: numpy.ndarray, ignored: numpy.ndarray, workers: int = 0) -> object
    """

def label_pair_rand_divide(*args, **kwargs) -> Any:
    """label_pair_rand_divide(arg0: float, arg1: float, /) -> object"""

def label_pair_rand_fscore(*args, **kwargs) -> Any:
    """
    label_pair_rand_fscore(arg0: float, arg1: float, arg2: float, arg3: float, /) -> object
    """

def label_pair_rand_error(*args, **kwargs) -> Any:
    """label_pair_rand_error(arg: int, /) -> object"""

def label_pair_counts_preweighted(*args, **kwargs) -> Any:
    """
    label_pair_counts_preweighted(truth: numpy.ndarray, test: numpy.ndarray, weights: numpy.ndarray, workers: int = 0) -> object
    """

def find_boundaries_into(*args, **kwargs) -> Any:
    """
    find_boundaries_into(input: numpy.ndarray, output: numpy.ndarray, connectivity: int, mode: int, background_bits: int, background_representable: bool, workers: int = 0) -> object
    """

def join_encode(*args, **kwargs) -> Any:
    """
    join_encode(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: int, arg3: numpy.dtype, arg4: numpy.dtype, /) -> numpy.ndarray
    """

def join_divmod(*args, **kwargs) -> Any:
    """
    join_divmod(arg0: numpy.ndarray, arg1: int, arg2: numpy.dtype, /) -> tuple
    """

def crop_view(*args, **kwargs) -> Any:
    """crop_view(array: numpy.ndarray, slices: tuple) -> object"""

def crop_copy_into(*args, **kwargs) -> Any:
    """crop_copy_into(input: numpy.ndarray, output: numpy.ndarray) -> None"""

class RegularGridPrepared:
    @property
    def space_size(self) -> float: ...

    @property
    def ndim(self) -> int: ...

def regular_grid_prepare(*args, **kwargs) -> Any:
    """
    regular_grid_prepare(arg0: numpy.ndarray, arg1: int, /) -> slimcv._core.RegularGridPrepared
    """

def regular_grid_suffix_product(*args, **kwargs) -> Any:
    """
    regular_grid_suffix_product(arg0: slimcv._core.RegularGridPrepared, arg1: int, /) -> float
    """

def regular_grid_finish(*args, **kwargs) -> Any:
    """
    regular_grid_finish(arg0: slimcv._core.RegularGridPrepared, arg1: float, /) -> tuple
    """

def util_view_as_blocks(*args, **kwargs) -> Any:
    """
    util_view_as_blocks(array: numpy.ndarray, block: collections.abc.Sequence[int]) -> tuple
    """

def util_view_as_windows(*args, **kwargs) -> Any:
    """
    util_view_as_windows(array: numpy.ndarray, window: collections.abc.Sequence[int], step: collections.abc.Sequence[int]) -> tuple
    """

def util_slice_view(*args, **kwargs) -> Any:
    """util_slice_view(array: numpy.ndarray, slices: tuple) -> object"""

def util_slice_copy_into(*args, **kwargs) -> Any:
    """
    util_slice_copy_into(input: numpy.ndarray, output: numpy.ndarray) -> None
    """

def mark_boundaries_color(*args, **kwargs) -> Any:
    """
    mark_boundaries_color(arg0: object | None, arg1: numpy.dtype, /) -> numpy.ndarray
    """

def mark_boundaries_prepare(*args, **kwargs) -> Any:
    """
    mark_boundaries_prepare(arg0: numpy.ndarray, arg1: bool, arg2: bool, arg3: int, /) -> numpy.ndarray
    """

def mark_boundaries_mask(*args, **kwargs) -> Any:
    """
    mark_boundaries_mask(arg0: numpy.ndarray, arg1: int, arg2: int, arg3: bool, arg4: int, /) -> numpy.ndarray
    """

def mark_boundaries_count(*args, **kwargs) -> Any:
    """mark_boundaries_count(arg: numpy.ndarray, /) -> int"""

def mark_boundaries_outline(*args, **kwargs) -> Any:
    """mark_boundaries_outline(arg: numpy.ndarray, /) -> numpy.ndarray"""

def mark_boundaries_paint(*args, **kwargs) -> Any:
    """
    mark_boundaries_paint(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: numpy.ndarray, /) -> bool
    """

def draw_multiblock_lbp(*args, **kwargs) -> Any:
    """
    draw_multiblock_lbp(image: numpy.ndarray, r: int, c: int, width: int, height: int, code: int, greater: numpy.ndarray, less: numpy.ndarray, alpha: float, first_product_float32: bool) -> numpy.ndarray
    """

def frt2(*args, **kwargs) -> Any:
    """frt2(a: numpy.ndarray) -> numpy.ndarray"""

def ifrt2(*args, **kwargs) -> Any:
    """
    ifrt2(a: numpy.ndarray, accumulator_bits: int, weak_scalar: bool, signed_sum: bool) -> numpy.ndarray
    """

def variation_of_information_csr(*args, **kwargs) -> Any:
    """
    variation_of_information_csr(data: numpy.ndarray, indices: numpy.ndarray, indptr: numpy.ndarray, rows: int, columns: int, workers: int = 0, log2_provider: object | None = None, matmul_provider: object | None = None) -> object
    """

def flood_mask(*args, **kwargs) -> Any:
    """
    flood_mask(image: numpy.ndarray, seed: collections.abc.Sequence[int], footprint: numpy.ndarray, fortran: bool, tolerance: bool, low: object | None, high: object | None) -> numpy.ndarray
    """

def flood_assign(*args, **kwargs) -> Any:
    """
    flood_assign(output: numpy.ndarray, mask: numpy.ndarray, values: numpy.ndarray) -> None
    """

def rolling_ball_apply(*args, **kwargs) -> Any:
    """
    rolling_ball_apply(image: numpy.ndarray, difference: numpy.ndarray, kernel_shape: collections.abc.Sequence[int], output: numpy.ndarray, nansafe: bool, workers: int) -> None
    """

def mesh_surface_area(*args, **kwargs) -> Any:
    """
    mesh_surface_area(actual_verts: numpy.ndarray, profile: int, buffer_elements: int, workers: int) -> object
    """

def euler_counts(*args, **kwargs) -> Any:
    """
    euler_counts(image: numpy.ndarray, volume: bool, workers: int) -> numpy.ndarray
    """

def euler_weighted(*args, **kwargs) -> Any:
    """
    euler_weighted(histogram: numpy.ndarray, coefficients: numpy.ndarray, volume: bool, workers: int) -> object
    """

def perimeter_counts(*args, **kwargs) -> Any:
    """
    perimeter_counts(image: numpy.ndarray, cross: bool, workers: int) -> numpy.ndarray
    """

def perimeter_weighted(*args, **kwargs) -> Any:
    """
    perimeter_weighted(histogram: numpy.ndarray, weights: numpy.ndarray, workers: int) -> float
    """

def crofton_counts(*args, **kwargs) -> Any:
    """crofton_counts(image: numpy.ndarray, workers: int) -> object"""

def crofton_perimeter(*args, **kwargs) -> Any:
    """
    crofton_perimeter(histogram: numpy.ndarray, coefficients: numpy.ndarray, workers: int) -> float
    """

def block_reduce_sum(*args, **kwargs) -> Any:
    """
    block_reduce_sum(image: numpy.ndarray, factors: collections.abc.Sequence) -> object
    """

def shannon_counts(*args, **kwargs) -> Any:
    """shannon_counts(image: numpy.ndarray, workers: int) -> object"""

def shannon_entropy_counts(*args, **kwargs) -> Any:
    """shannon_entropy_counts(counts: numpy.ndarray, workers: int) -> float"""

components_interface_version: int = 1

def components_background(*args, **kwargs) -> Any:
    """components_background(arg: object | None, /) -> int"""

def components_prepare_index(*args, **kwargs) -> Any:
    """components_prepare_index(arg: numpy.ndarray, /) -> tuple"""

def components_prepare_bool(*args, **kwargs) -> Any:
    """components_prepare_bool(arg: numpy.ndarray, /) -> numpy.ndarray"""

def components_label(*args, **kwargs) -> Any:
    """
    components_label(arg0: numpy.ndarray, arg1: int, arg2: int, arg3: bool, arg4: numpy.dtype, /) -> tuple
    """

def components_label_dense(*args, **kwargs) -> Any:
    """
    components_label_dense(image: numpy.ndarray, background: int, connectivity: int, dtype: numpy.dtype) -> object
    """

def components_relabel_sequential_fast(*args, **kwargs) -> Any:
    """
    components_relabel_sequential_fast(image: numpy.ndarray, offset: int) -> object
    """

def components_clear_border_fast(*args, **kwargs) -> Any:
    """
    components_clear_border_fast(image: numpy.ndarray, buffer_size: int) -> object
    """

def components_remove_small_objects_fast(*args, **kwargs) -> Any:
    """
    components_remove_small_objects_fast(image: numpy.ndarray, max_size: int, connectivity: int) -> object
    """

component_consumers_interface_version: int = 1

consumer_dense_assignment_version: int = 1

def consumer_copy(*args, **kwargs) -> Any:
    """
    consumer_copy(arg0: numpy.ndarray, arg1: object | None, arg2: bool, /) -> numpy.ndarray
    """

def consumer_assign(*args, **kwargs) -> Any:
    """
    consumer_assign(arg0: numpy.ndarray, arg1: object | None, /) -> numpy.ndarray
    """

def consumer_indices(*args, **kwargs) -> Any:
    """consumer_indices(arg: numpy.ndarray, /) -> numpy.ndarray"""

def consumer_empty(*args, **kwargs) -> Any:
    """
    consumer_empty(arg0: collections.abc.Sequence[int], arg1: numpy.dtype, /) -> numpy.ndarray
    """

def consumer_arange(*args, **kwargs) -> Any:
    """
    consumer_arange(arg0: object | None, arg1: object | None, arg2: object | None, /) -> numpy.ndarray
    """

def consumer_sequence(*args, **kwargs) -> Any:
    """
    consumer_sequence(arg0: int, arg1: int, arg2: bool, arg3: numpy.dtype, /) -> numpy.ndarray
    """

def consumer_min_negative(*args, **kwargs) -> Any:
    """consumer_min_negative(arg: numpy.ndarray, /) -> bool"""

def consumer_bool_keys(*args, **kwargs) -> Any:
    """consumer_bool_keys(arg: numpy.ndarray, /) -> numpy.ndarray"""

def consumer_isolated_labels(*args, **kwargs) -> Any:
    """consumer_isolated_labels(keys: numpy.ndarray) -> numpy.ndarray"""

def consumer_invert(*args, **kwargs) -> Any:
    """
    consumer_invert(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> numpy.ndarray
    """

def consumer_count(*args, **kwargs) -> Any:
    """consumer_count(arg: numpy.ndarray, /) -> slimcv._core._ConsumerCounts"""

def consumer_filter(*args, **kwargs) -> Any:
    """
    consumer_filter(arg0: numpy.ndarray, arg1: slimcv._core._ConsumerCounts, arg2: float, arg3: numpy.ndarray, /) -> numpy.ndarray
    """

def consumer_border(*args, **kwargs) -> Any:
    """
    consumer_border(arg0: collections.abc.Sequence[int], arg1: collections.abc.Sequence[int], arg2: collections.abc.Sequence[int], /) -> numpy.ndarray
    """

def consumer_clear(*args, **kwargs) -> Any:
    """
    consumer_clear(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: int, arg3: numpy.ndarray, arg4: object | None, /) -> numpy.ndarray
    """

def consumer_unique(*args, **kwargs) -> Any:
    """consumer_unique(arg: numpy.ndarray, /) -> numpy.ndarray"""

def consumer_map(*args, **kwargs) -> Any:
    """
    consumer_map(index: numpy.ndarray, keys: numpy.ndarray, values: numpy.ndarray, out: object | None = None, relabel: bool = False) -> numpy.ndarray
    """

def consumer_max(*args, **kwargs) -> Any:
    """consumer_max(arg: numpy.ndarray, /) -> object"""

def consumer_dense_assign(*args, **kwargs) -> Any:
    """
    consumer_dense_assign(arg0: object | None, arg1: object | None, arg2: object | None, /) -> object
    """

def consumer_dense(*args, **kwargs) -> Any:
    """
    consumer_dense(arg0: object | None, arg1: object | None, arg2: object | None, arg3: object | None, /) -> object
    """

def consumer_scatter(*args, **kwargs) -> Any:
    """
    consumer_scatter(arg0: numpy.ndarray, arg1: object | None, arg2: object | None, /) -> None
    """

def consumer_compact(*args, **kwargs) -> Any:
    """consumer_compact(arg: numpy.ndarray, /) -> tuple"""

rank_histogram_capabilities: int = 8191

rank_alias_capabilities: int = 480

rank_alias_interface: str = 'rank-alias-v1'

rank_statistics_interface: str = 'rank-statistics-v1'

rank_statistics_capabilities: int = 57344

rank_vector_interface: str = 'rank-vector-v1'

rank_vector_capabilities: int = 65536

rank_percentile_interface: str = 'rank-percentile-v1'

rank_percentile_capabilities: int = 66977792

rank_bilateral_interface: str = 'rank-bilateral-v1'

rank_bilateral_capabilities: int = 469762048

rank_decisions_interface: str = 'rank-decisions-v1'

rank_decisions_capabilities: int = 1610612736

def rank_convert(*args, **kwargs) -> Any:
    """rank_convert(arg: numpy.ndarray, /) -> tuple"""

def rank_positive(*args, **kwargs) -> Any:
    """rank_positive(arg: numpy.ndarray, /) -> tuple"""

def rank_bins(*args, **kwargs) -> Any:
    """rank_bins(arg: numpy.ndarray, /) -> int"""

def rank_noise_footprint(*args, **kwargs) -> Any:
    """
    rank_noise_footprint(arg0: object | None, arg1: collections.abc.Sequence[object], /) -> object
    """

def rank_run(*args, **kwargs) -> Any:
    """
    rank_run(image: numpy.ndarray, footprint: numpy.ndarray, mask: object | None, output: numpy.ndarray, shifts: collections.abc.Sequence[object], bins: int, operation: int) -> None
    """

def rank_statistics_run(*args, **kwargs) -> Any:
    """
    rank_statistics_run(image: numpy.ndarray, footprint: numpy.ndarray, mask: object | None, output: numpy.ndarray, shifts: collections.abc.Sequence[object], bins: int, operation: int) -> None
    """

def rank_windowed_histogram_run(*args, **kwargs) -> Any:
    """
    rank_windowed_histogram_run(image: numpy.ndarray, footprint: numpy.ndarray, mask: object | None, output: numpy.ndarray, shifts: collections.abc.Sequence[object], bins: int) -> None
    """

def rank_percentile_run(*args, **kwargs) -> Any:
    """
    rank_percentile_run(image: numpy.ndarray, footprint: numpy.ndarray, mask: object | None, output: numpy.ndarray, shifts: collections.abc.Sequence[object], bins: int, operation: int, p0: object | None, p1: object | None) -> None
    """

def rank_decisions_run(*args, **kwargs) -> Any:
    """
    rank_decisions_run(image: numpy.ndarray, footprint: numpy.ndarray, mask: object | None, output: numpy.ndarray, shifts: collections.abc.Sequence[object], bins: int, operation: int) -> None
    """

def rank_bilateral_run(*args, **kwargs) -> Any:
    """
    rank_bilateral_run(image: numpy.ndarray, footprint: numpy.ndarray, mask: object | None, output: numpy.ndarray, shifts: collections.abc.Sequence[object], bins: int, operation: int, s0: object | None, s1: object | None) -> None
    """

def projective_apply(*args, **kwargs) -> Any:
    """
    projective_apply(points: numpy.ndarray, matrix: numpy.ndarray) -> object
    """

def projective_apply_checked(*args, **kwargs) -> Any:
    """
    projective_apply_checked(points: numpy.ndarray, matrix: numpy.ndarray) -> tuple
    """

tv_chambolle_interface: str = 'tv-chambolle-stages-v1'

tv_chambolle_capabilities: int = 63

def tv_chambolle_divergence_into(*args, **kwargs) -> Any:
    """
    tv_chambolle_divergence_into(p: numpy.ndarray, d: numpy.ndarray) -> None
    """

def tv_chambolle_gradient_into(*args, **kwargs) -> Any:
    """
    tv_chambolle_gradient_into(out: numpy.ndarray, g: numpy.ndarray) -> None
    """

def tv_chambolle_norm_into(*args, **kwargs) -> Any:
    """tv_chambolle_norm_into(g: numpy.ndarray, norm: numpy.ndarray) -> None"""

def tv_chambolle_dual_into(*args, **kwargs) -> Any:
    """
    tv_chambolle_dual_into(p: numpy.ndarray, g: numpy.ndarray, denominator: numpy.ndarray, tau_work: float) -> None
    """

tv_chambolle_finite_interface: str = 'tv-chambolle-finite-v1'

tv_chambolle_finite_capabilities: int = 3

tv_chambolle_finite_profiles: tuple = ('1.24.4', '2.5.4')

def tv_chambolle_finite_run(*args, **kwargs) -> Any:
    """
    tv_chambolle_finite_run(image: numpy.ndarray, p: numpy.ndarray, g: numpy.ndarray, d: numpy.ndarray, weight: float, eps: float, max_iterations: int, profile: str, buffer_elements: int, trace: bool = False) -> tuple
    """

tv_bregman_interface: str = 'tv-bregman-prepared-v1'

tv_bregman_capabilities: int = 3

tv_bregman_parallel_sweep: bool = False

def tv_bregman_run(*args, **kwargs) -> Any:
    """
    tv_bregman_run(image: object | None, weight: object | None, max_num_iter: object | None, eps: object | None, isotropic: object | None, out: object | None, *, trace: bool = False) -> object
    """

max_tree_interface: str = 'max-tree-prepared-v1'

max_tree_type_capabilities: int = 1023

max_tree_operation_capabilities: int = 63

max_tree_parallel_traversal: bool = False

max_tree_stage_interface: str = 'max-tree-stages-v1'

max_tree_stage_capabilities: int = 31

def max_tree_counts(*args, **kwargs) -> Any:
    """max_tree_counts(reset: bool = False) -> dict"""

def max_tree_run(*args, **kwargs) -> Any:
    """
    max_tree_run(image: object | None, output: object | None, parent: object | None, traverser: object | None, operation: object | None, connectivity: object | None, threshold: object | None, provided: bool = False) -> dict
    """

def max_tree_build_stage(*args, **kwargs) -> Any:
    """
    max_tree_build_stage(arg0: object | None, arg1: object | None, arg2: object | None, arg3: object | None, arg4: object | None, arg5: object | None, arg6: object | None, arg7: object | None, /) -> None
    """

def max_tree_area_stage(*args, **kwargs) -> Any:
    """
    max_tree_area_stage(arg0: object | None, arg1: object | None, arg2: object | None, arg3: object | None, /) -> None
    """

def max_tree_extension_stage(*args, **kwargs) -> Any:
    """
    max_tree_extension_stage(arg0: object | None, arg1: object | None, arg2: object | None, arg3: object | None, arg4: object | None, arg5: object | None, arg6: object | None, /) -> None
    """

def max_tree_filter_stage(*args, **kwargs) -> Any:
    """
    max_tree_filter_stage(arg0: object | None, arg1: object | None, arg2: object | None, arg3: object | None, arg4: object | None, arg5: object | None, /) -> None
    """

def max_tree_maxima_stage(*args, **kwargs) -> Any:
    """
    max_tree_maxima_stage(arg0: object | None, arg1: object | None, arg2: object | None, arg3: object | None, /) -> None
    """

matrix_transform_interface: str = 'matrix-transform-math-v1'

matrix_transform_capabilities: int = 31

def matrix_transform_run(*args, **kwargs) -> Any:
    """
    matrix_transform_run(points: numpy.ndarray, matrix: numpy.ndarray, profile: int) -> tuple
    """

matrix_transform_v2_interface: str = 'matrix-transform-math-v2'

matrix_transform_v2_capabilities: int = 63

def matrix_transform_run_v2(*args, **kwargs) -> Any:
    """
    matrix_transform_run_v2(points: numpy.ndarray, matrix: numpy.ndarray, profile: int) -> tuple
    """

def matrix_transform_v2_completed(*args, **kwargs) -> Any:
    """matrix_transform_v2_completed() -> int"""

matrix_transform_v3_interface: str = 'matrix-transform-math-v3'

matrix_transform_v3_capabilities: int = 1023

def matrix_transform_run_v3(*args, **kwargs) -> Any:
    """
    matrix_transform_run_v3(points: numpy.ndarray, matrix: numpy.ndarray, profile: int) -> tuple
    """

def matrix_transform_v3_completed(*args, **kwargs) -> Any:
    """matrix_transform_v3_completed() -> int"""

def matrix_transform_completed(*args, **kwargs) -> Any:
    """matrix_transform_completed() -> int"""

reconstruction_interface: str = 'reconstruction-v1'

reconstruction_capabilities: int = 3

reconstruction_parallel_flood: bool = False

def reconstruction_counts(*args, **kwargs) -> Any:
    """reconstruction_counts(reset: bool = False) -> dict"""

def reconstruction_negative_zero(*args, **kwargs) -> Any:
    """
    reconstruction_negative_zero(seed: numpy.ndarray, mask: numpy.ndarray) -> bool
    """

def reconstruction_ordered(*args, **kwargs) -> Any:
    """
    reconstruction_ordered(seed: numpy.ndarray, mask: numpy.ndarray, method: int) -> bool
    """

def reconstruction_run(*args, **kwargs) -> Any:
    """
    reconstruction_run(seed: numpy.ndarray, mask: numpy.ndarray, footprint: numpy.ndarray, offset: numpy.ndarray, method: int, zero: object | None = None, queue: int = 0) -> tuple
    """

def active_contour_finite(*args, **kwargs) -> Any:
    """
    active_contour_finite(image: object | None, snake: object | None, alpha: object | None, beta: object | None, w_line: object | None, w_edge: object | None, gamma: object | None, max_px_move: object | None, max_num_iter: object | None, convergence: object | None, boundary_condition: object | None) -> object
    """

def blob_detect(*args, **kwargs) -> Any:
    """
    blob_detect(image: numpy.ndarray, method: int, scales: collections.abc.Sequence[collections.abc.Sequence[float]], scalar_sigma: bool, normalization: float, threshold: float | None, threshold_relative: float | None, overlap: float, exclude_border: collections.abc.Sequence[int]) -> object
    """

def brief_sample(*args, **kwargs) -> Any:
    """
    brief_sample(image: numpy.ndarray, keypoints: numpy.ndarray, first: numpy.ndarray, second: numpy.ndarray, descriptors: numpy.ndarray) -> None
    """

def canny_native(*args, **kwargs) -> Any:
    """
    canny_native(input: object | None, mask: object | None, weights: object | None, border: int, cval: float, low: float, high: float, quantiles: bool, wide_quantile: bool, constant_bleed: bool) -> object
    """

def censure_detect(*args, **kwargs) -> Any:
    """
    censure_detect(image: numpy.ndarray, min_scale: int, max_scale: int, mode: int, non_max_threshold: float, line_threshold: float) -> object
    """

def chan_vese_evolve(*args, **kwargs) -> Any:
    """
    chan_vese_evolve(image: numpy.ndarray, level_set: numpy.ndarray, mu: float, lambda1: float, lambda2: float, tol: float, max_num_iter: int, dt: float, extended_output: bool, reduction_buffer: int) -> object
    """

def corner_fast_apply(*args, **kwargs) -> Any:
    """
    corner_fast_apply(image: object | None, n: object | None, threshold: object | None) -> object
    """

def corner_orientations_apply(*args, **kwargs) -> Any:
    """
    corner_orientations_apply(image: object | None, corners: object | None, mask: object | None) -> object
    """

def data_checkerboard(*args, **kwargs) -> Any:
    """data_checkerboard() -> numpy.ndarray"""

def data_loaders_a_copy(*args, **kwargs) -> Any:
    """
    data_loaders_a_copy(payload: bytes, dtype: numpy.dtype, shape: collections.abc.Sequence[int]) -> numpy.ndarray
    """

def data_loaders_b_materialize(*args, **kwargs) -> Any:
    """
    data_loaders_b_materialize(pixels: bytes, dtype: numpy.dtype, shape: collections.abc.Sequence[int]) -> numpy.ndarray
    """

def data_shepp_logan_phantom(*args, **kwargs) -> Any:
    """data_shepp_logan_phantom() -> numpy.ndarray"""

def epipolar_lines(*args, **kwargs) -> Any:
    """epipolar_lines(points: numpy.ndarray, matrix: numpy.ndarray) -> object"""

def epipolar_residuals(*args, **kwargs) -> Any:
    """
    epipolar_residuals(src: numpy.ndarray, dst: numpy.ndarray, matrix: numpy.ndarray) -> object
    """

def epipolar_constraints(*args, **kwargs) -> Any:
    """
    epipolar_constraints(src: numpy.ndarray, dst: numpy.ndarray, scaling: int) -> object
    """

def epipolar_matrix(*args, **kwargs) -> Any:
    """
    epipolar_matrix(u: numpy.ndarray, values: numpy.ndarray, vt: numpy.ndarray, src: numpy.ndarray, dst: numpy.ndarray, essential: bool) -> object
    """

def local_binary_pattern_u8(*args, **kwargs) -> Any:
    """
    local_binary_pattern_u8(image: numpy.ndarray, points: int, radius: float, method: int) -> object
    """

def multiblock_lbp_native(*args, **kwargs) -> Any:
    """
    multiblock_lbp_native(image: numpy.ndarray, r: int, c: int, width: int, height: int) -> object
    """

def hog_native(*args, **kwargs) -> Any:
    """
    hog_native(image: numpy.ndarray, bins: int, cell_rows: int, cell_cols: int, block_rows: int, block_cols: int, norm: int, visualize: bool, sqrt: bool, flatten: bool) -> object
    """

def daisy_native(*args, **kwargs) -> Any:
    """
    daisy_native(image: numpy.ndarray, step: int, radius: int, histograms: int, orientations: int, norm: int, sigmas: collections.abc.Sequence[float], radii: collections.abc.Sequence[float]) -> object
    """

def match_template_native(*args, **kwargs) -> Any:
    """
    match_template_native(image: numpy.ndarray, template: numpy.ndarray, pad: bool, constant: float) -> object
    """

def multiscale_basic_features_native(*args, **kwargs) -> Any:
    """
    multiscale_basic_features_native(image: numpy.ndarray, intensity: bool, edges: bool, texture: bool, sigmas: collections.abc.Sequence[float]) -> object
    """

def felzenszwalb_prepared(*args, **kwargs) -> Any:
    """
    felzenszwalb_prepared(image: numpy.ndarray, scale: float, min_size: int, byte_gray: bool = False) -> object
    """

def segment_gather_training(*args, **kwargs) -> Any:
    """
    segment_gather_training(labels: numpy.ndarray, features: numpy.ndarray) -> object
    """

def threshold_panel_histogram(*args, **kwargs) -> Any:
    """threshold_panel_histogram(image: numpy.ndarray) -> object"""

def segment_stamp_polygon(*args, **kwargs) -> Any:
    """
    segment_stamp_polygon(rows: collections.abc.Sequence[float], columns: collections.abc.Sequence[float], first: collections.abc.Sequence[int], last: collections.abc.Sequence[int], output: numpy.ndarray, label: int) -> bool
    """

def measure_geometric_fit(*args, **kwargs) -> Any:
    """measure_geometric_fit(data: numpy.ndarray, ellipse: bool) -> object"""

def measure_geometric_residuals(*args, **kwargs) -> Any:
    """
    measure_geometric_residuals(data: numpy.ndarray, center: numpy.ndarray, radius: float, axis_lengths: object | None, theta: float) -> object
    """

def measure_geometric_predict(*args, **kwargs) -> Any:
    """
    measure_geometric_predict(cosine: numpy.ndarray, sine: numpy.ndarray, center: numpy.ndarray, radius: float, axis_lengths: object | None, theta: float) -> object
    """

def measure_ransac_loop(*args, **kwargs) -> Any:
    """
    measure_ransac_loop(data: object | None, model_class: object | None, rng: object | None, indices: object | None, samples: int, minimum: int, threshold: object | None, trials: float, stop_samples: float, stop_residuals: object | None, probability: float, validate_data: object | None, validate_model: object | None, warn: object | None, native_residuals: object | None) -> tuple
    """

class GraphPathsGrid:
    def __init__(self, arg0: object | None, arg1: object | None, arg2: object | None, arg3: bool, /) -> None: ...

    def solve(self, costs: numpy.ndarray, starts: object | None, ends: object | None, mode: int, all_ends: bool, use_ends: bool, max_visits: int, max_step: float, distance: numpy.ndarray, predecessor: numpy.ndarray, callbacks: tuple, pending: object | None, scan_costs: bool = True, track_pending: bool = True) -> object: ...

    def trace(self, distance: numpy.ndarray, predecessor: numpy.ndarray, end: int) -> list: ...

def graph_paths_offsets(*args, **kwargs) -> Any:
    """graph_paths_offsets(arg0: int, arg1: int, /) -> list"""

def graph_paths_check_storage(*args, **kwargs) -> Any:
    """graph_paths_check_storage(array: numpy.ndarray) -> None"""

def graph_paths_route(*args, **kwargs) -> Any:
    """
    graph_paths_route(grid: slimcv._core.GraphPathsGrid, costs: numpy.ndarray, start: int, end: int, geometric: bool, scan_costs: bool = True) -> object
    """

def graph_paths_shortest(*args, **kwargs) -> Any:
    """
    graph_paths_shortest(costs: numpy.ndarray, shape: object | None, reach: int, axis: int, output_indexlist: bool, row_major: bool = False, scan_costs: bool = True) -> object
    """

def graph_paths_pixel(*args, **kwargs) -> Any:
    """
    graph_paths_pixel(grid: slimcv._core.GraphPathsGrid, mask: object | None, image: object | None = None, index_bytes: int = 4) -> object
    """

def graph_rag_color_graph(*args, **kwargs) -> Any:
    """
    graph_rag_color_graph(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: int, arg3: int, arg4: bool, arg5: object | None, /) -> object
    """

def graph_rag_boundary_graph(*args, **kwargs) -> Any:
    """
    graph_rag_boundary_graph(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: int, arg3: bool, /) -> object
    """

def graph_rag_boundary_csr_build(*args, **kwargs) -> Any:
    """
    graph_rag_boundary_csr_build(labels: numpy.ndarray, values: numpy.ndarray, connectivity: int, wide: bool, slots: int = 0) -> object
    """

def graph_rag_boundary_csr_collapse(*args, **kwargs) -> Any:
    """
    graph_rag_boundary_csr_collapse(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: numpy.ndarray, /) -> tuple
    """

def graph_rag_gather(*args, **kwargs) -> Any:
    """
    graph_rag_gather(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> numpy.ndarray
    """

def graph_rag_mapped_centroids(*args, **kwargs) -> Any:
    """
    graph_rag_mapped_centroids(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: int, arg3: bool, /) -> tuple
    """

def graph_rag_fiedler(*args, **kwargs) -> Any:
    """
    graph_rag_fiedler(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: numpy.ndarray, arg3: numpy.ndarray, arg4: numpy.ndarray, arg5: numpy.ndarray, arg6: numpy.ndarray, arg7: numpy.ndarray, arg8: int, /) -> object
    """

def graph_rag_cut_normalized(*args, **kwargs) -> Any:
    """
    graph_rag_cut_normalized(arg0: object | None, arg1: object | None, arg2: int, arg3: bool, arg4: float, arg5: object | None, arg6: numpy.ndarray, arg7: object | None, /) -> bool
    """

def graph_rag_merge_hierarchical(*args, **kwargs) -> Any:
    """
    graph_rag_merge_hierarchical(graph: object | None, threshold: object | None, in_place: bool, merge: object | None, weight: object | None, min_weight: object | None, atlas_type: object | None, heapify: collections.abc.Callable, node_view_type: object | None = None, adj_view_type: object | None = None, rag_copy: bool = False) -> bool
    """

def graph_rag_copy_data(*args, **kwargs) -> Any:
    """graph_rag_copy_data(arg0: dict, arg1: dict, arg2: tuple, /) -> object"""

def graph_rag_merge_mapping(*args, **kwargs) -> Any:
    """
    graph_rag_merge_mapping(arg0: dict, arg1: int, arg2: tuple, /) -> object
    """

def graph_rag_label_slots(*args, **kwargs) -> Any:
    """
    graph_rag_label_slots(labels: numpy.ndarray, require_max_plus_one: bool = True) -> int
    """

def graph_rag_check(*args, **kwargs) -> Any:
    """graph_rag_check(arg: numpy.ndarray, /) -> None"""

def graph_rag_adjacency(*args, **kwargs) -> Any:
    """graph_rag_adjacency(arg0: numpy.ndarray, arg1: int, /) -> list"""

def graph_rag_colors(*args, **kwargs) -> Any:
    """
    graph_rag_colors(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: int, /) -> dict
    """

def graph_rag_threshold(*args, **kwargs) -> Any:
    """
    graph_rag_threshold(arg0: dict, arg1: dict, arg2: object | None, arg3: tuple, arg4: tuple, arg5: int, /) -> object
    """

def graph_rag_apply_threshold(*args, **kwargs) -> Any:
    """
    graph_rag_apply_threshold(adjacency: dict, nodes: dict, threshold: object | None, slots: int, mutate: bool = True) -> object
    """

def graph_rag_central(*args, **kwargs) -> Any:
    """
    graph_rag_central(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: numpy.ndarray, /) -> numpy.ndarray
    """

def graph_rag_spectral(*args, **kwargs) -> Any:
    """
    graph_rag_spectral(vector: numpy.ndarray, degrees: numpy.ndarray, offsets: numpy.ndarray, indices: numpy.ndarray, weights: numpy.ndarray, cuts: int, symmetric: bool = False) -> tuple
    """

def graycomatrix_can_borrow(*args, **kwargs) -> Any:
    """graycomatrix_can_borrow(image: numpy.ndarray) -> bool"""

def graycomatrix_apply(*args, **kwargs) -> Any:
    """
    graycomatrix_apply(image: numpy.ndarray, distances: numpy.ndarray, angles: numpy.ndarray, levels: int, symmetric: bool, normed: bool, workers: int = 0) -> object
    """

def graycoprops_apply(*args, **kwargs) -> Any:
    """
    graycoprops_apply(P: numpy.ndarray, prop: object | None, workers: int = 0, policy: object | None = None) -> numpy.ndarray
    """

def io_stack_api(*args, **kwargs) -> Any:
    """
    io_stack_api(arg0: list, arg1: type, arg2: object | None, arg3: object | None, /) -> tuple
    """

def io_concatenate(*args, **kwargs) -> Any:
    """
    io_concatenate(arg0: collections.abc.Sequence, arg1: type, arg2: bool, /) -> object
    """

def io_gray_png_low_contrast(*args, **kwargs) -> Any:
    """io_gray_png_low_contrast(array: numpy.ndarray) -> object"""

def io_decode_netpbm(*args, **kwargs) -> Any:
    """io_decode_netpbm(arg0: bytes, arg1: int, /) -> object"""

def io_netpbm_header(*args, **kwargs) -> Any:
    """io_netpbm_header(arg0: numpy.ndarray, arg1: bool, /) -> object"""

def io_read_features(*args, **kwargs) -> Any:
    """io_read_features(arg0: bytes, arg1: bool, /) -> object"""

def line_model_nd_two_point(*args, **kwargs) -> Any:
    """line_model_nd_two_point(arg: object | None, /) -> object"""

def line_model_nd_predict_2d(*args, **kwargs) -> Any:
    """
    line_model_nd_predict_2d(x: object | None, origin: object | None, direction: object | None, axis: int) -> object
    """

def line_model_nd_predict_3d(*args, **kwargs) -> Any:
    """
    line_model_nd_predict_3d(x: object | None, origin: object | None, direction: object | None, axis: int) -> object
    """

def measure_marching_cubes(*args, **kwargs) -> Any:
    """
    measure_marching_cubes(volume: numpy.ndarray, level: float, step: int, classic: bool, mask: object | None, compact: object | None = False, descent: bool = False) -> tuple
    """

def measure_marching_cubes_remove_degenerate(*args, **kwargs) -> Any:
    """
    measure_marching_cubes_remove_degenerate(vertices: numpy.ndarray, faces: numpy.ndarray, normals: numpy.ndarray, values: numpy.ndarray) -> tuple
    """

def measure_marching_cubes_check_storage(*args, **kwargs) -> Any:
    """measure_marching_cubes_check_storage(array: numpy.ndarray) -> None"""

def morphological_snakes_supported(*args, **kwargs) -> Any:
    """morphological_snakes_supported(image: numpy.ndarray) -> bool"""

def inverse_gaussian_gradient(*args, **kwargs) -> Any:
    """
    inverse_gaussian_gradient(image: numpy.ndarray, alpha: float, sigma: float) -> object
    """

def morphological_chan_vese(*args, **kwargs) -> Any:
    """
    morphological_chan_vese(image: numpy.ndarray, initial: numpy.ndarray, iterations: int, smoothing: int, lambda1: float, lambda2: float, phase: bool) -> object
    """

def morphological_geodesic_active_contour(*args, **kwargs) -> Any:
    """
    morphological_geodesic_active_contour(image: numpy.ndarray, initial: numpy.ndarray, iterations: int, smoothing: int, balloon: int, threshold: float, phase: bool) -> object
    """

def orb_image(*args, **kwargs) -> Any:
    """orb_image(image: numpy.ndarray) -> object"""

def orb_reduce(*args, **kwargs) -> Any:
    """
    orb_reduce(image: numpy.ndarray, rows: int, cols: int, weights: collections.abc.Sequence[float], legacy_zoom: bool) -> numpy.ndarray
    """

def orb_detect_octave(*args, **kwargs) -> Any:
    """
    orb_detect_octave(image: numpy.ndarray, fast_n: int, threshold: float, k: float, weights: collections.abc.Sequence[float], compute_orientations: bool = True) -> tuple
    """

def orb_orient_octave(*args, **kwargs) -> Any:
    """
    orb_orient_octave(image: numpy.ndarray, points: numpy.ndarray) -> numpy.ndarray
    """

def orb_extract_octave(*args, **kwargs) -> Any:
    """
    orb_extract_octave(image: numpy.ndarray, coordinates: numpy.ndarray, orientations: numpy.ndarray) -> tuple
    """

def peak_local_max_2d(*args, **kwargs) -> Any:
    """
    peak_local_max_2d(image: numpy.ndarray, labels: object | None, min_distance: int, threshold_abs: float | None, threshold_rel: float | None, border: collections.abc.Sequence[int], max_peaks: int, max_peaks_per_label: int, norm: int, corner: bool, indices: bool, wide_relative_product: bool = False, p_norm: float = 2) -> object
    """

def corner_subpix_2d(*args, **kwargs) -> Any:
    """
    corner_subpix_2d(image: numpy.ndarray, corners: numpy.ndarray, window_size: int, critical_dot: float, critical_edge: float) -> object
    """

def phase_cross_correlation(*args, **kwargs) -> Any:
    """
    phase_cross_correlation(reference: object | None, moving: object | None, factor: int, fourier: bool, normalize: bool) -> object
    """

def piecewise_affine_fit(*args, **kwargs) -> Any:
    """
    piecewise_affine_fit(src: numpy.ndarray, dst: numpy.ndarray, simplices: numpy.ndarray) -> object
    """

def piecewise_affine_apply(*args, **kwargs) -> Any:
    """
    piecewise_affine_apply(triangles: numpy.ndarray, matrices: numpy.ndarray, coords: numpy.ndarray) -> object
    """

def polygon_perimeter(*args, **kwargs) -> Any:
    """
    polygon_perimeter(r: object | None, c: object | None, shape: object | None, clip: bool) -> object
    """

def polynomial_apply(*args, **kwargs) -> Any:
    """
    polynomial_apply(coords: numpy.ndarray, params: numpy.ndarray) -> object
    """

def polynomial_constraints(*args, **kwargs) -> Any:
    """
    polynomial_constraints(src: numpy.ndarray, dst: numpy.ndarray, order: int, weights: object | None) -> object
    """

def quickshift_prepared(*args, **kwargs) -> Any:
    """
    quickshift_prepared(image: numpy.ndarray, noise: numpy.ndarray, kernel_size: float, max_dist: float) -> object
    """

def random_walker(*args, **kwargs) -> Any:
    """
    random_walker(data: object | None, labels: object | None, beta: float, tol: float, prob_tol: float, spacing: collections.abc.Sequence[float], return_full_prob: bool) -> object
    """

def rectangle_perimeter(*args, **kwargs) -> Any:
    """
    rectangle_perimeter(start: object | None, end_or_extent: object | None, use_extent: bool, shape: object | None, clip: bool) -> object
    """

def optical_flow_ilk(*args, **kwargs) -> Any:
    """
    optical_flow_ilk(arg0: object | None, arg1: object | None, arg2: bool, arg3: int, arg4: int, arg5: bool, arg6: bool, /) -> object
    """

def optical_flow_tvl1(*args, **kwargs) -> Any:
    """
    optical_flow_tvl1(arg0: object | None, arg1: object | None, arg2: bool, arg3: float, arg4: float, arg5: int, arg6: int, arg7: float, arg8: bool, /) -> object
    """

def remove_objects_by_distance_integer(*args, **kwargs) -> Any:
    """
    remove_objects_by_distance_integer(label_image: object | None, min_distance: float, p_norm: float, spacing: collections.abc.Sequence[float], priority: object | None) -> object
    """

def resize_local_mean_bounded(*args, **kwargs) -> Any:
    """
    resize_local_mean_bounded(image: numpy.ndarray, rows: int, columns: int, preserve_range: bool) -> object
    """

def restoration_nl_means(*args, **kwargs) -> Any:
    """
    restoration_nl_means(image: numpy.ndarray, rank: int, patch: int, distance: int, h: float, sigma: float) -> object
    """

def restoration_estimate_sigma(*args, **kwargs) -> Any:
    """
    restoration_estimate_sigma(image: numpy.ndarray, rank: int, channels: bool) -> object
    """

def restoration_wavelet(*args, **kwargs) -> Any:
    """
    restoration_wavelet(image: numpy.ndarray, rank: int, length: int, levels: int, sigma: float, automatic: bool, soft: bool, bayes: bool) -> object
    """

def restoration_inpaint(*args, **kwargs) -> Any:
    """
    restoration_inpaint(image: numpy.ndarray, mask: numpy.ndarray) -> object
    """

def restoration_unwrap(*args, **kwargs) -> Any:
    """
    restoration_unwrap(image: numpy.ndarray, deterministic: bool) -> object
    """

def restoration_richardson_lucy(*args, **kwargs) -> Any:
    """
    restoration_richardson_lucy(image: numpy.ndarray, psf: numpy.ndarray, iterations: int, clip: bool, epsilon: float) -> object
    """

def restoration_extra_transfer(*args, **kwargs) -> Any:
    """
    restoration_extra_transfer(input: numpy.ndarray, shape: collections.abc.Sequence[int]) -> numpy.ndarray
    """

def restoration_extra_laplacian(*args, **kwargs) -> Any:
    """
    restoration_extra_laplacian(arg0: collections.abc.Sequence[int], arg1: bool, /) -> numpy.ndarray
    """

def restoration_extra_wiener(*args, **kwargs) -> Any:
    """
    restoration_extra_wiener(image: numpy.ndarray, transfer: numpy.ndarray, reg: object | None, balance: float, clip: bool) -> object
    """

def restoration_extra_gibbs_forward(*args, **kwargs) -> Any:
    """restoration_extra_gibbs_forward(image: numpy.ndarray) -> numpy.ndarray"""

def restoration_extra_gibbs_inverse(*args, **kwargs) -> Any:
    """
    restoration_extra_gibbs_inverse(data: numpy.ndarray, shape: collections.abc.Sequence[int]) -> numpy.ndarray
    """

def restoration_extra_gibbs_accumulate(*args, **kwargs) -> Any:
    """
    restoration_extra_gibbs_accumulate(data: numpy.ndarray, transfer: numpy.ndarray, reg: numpy.ndarray, power: numpy.ndarray, reg_power: numpy.ndarray, noise: float, prior: float, normals: numpy.ndarray, total: numpy.ndarray, count: int, measure_delta: bool = True) -> list[float]
    """

def restoration_extra_denoise_batch(*args, **kwargs) -> Any:
    """
    restoration_extra_denoise_batch(image: numpy.ndarray, interpolation: object | None, jobs: collections.abc.Sequence[collections.abc.Sequence[int]], stride: int, masked: bool, compact: bool, bregman: bool, weight: float, eps: float, iterations: int, profile_or_isotropic: bool, buffer_elements: int) -> object
    """

def restoration_extra_phase_input(*args, **kwargs) -> Any:
    """
    restoration_extra_phase_input(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: collections.abc.Sequence[int], arg3: int, /) -> numpy.ndarray
    """

def restoration_extra_phase_store(*args, **kwargs) -> Any:
    """
    restoration_extra_phase_store(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: collections.abc.Sequence[int], arg3: int, arg4: bool, /) -> None
    """

def restoration_extra_squared_error(*args, **kwargs) -> Any:
    """
    restoration_extra_squared_error(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: collections.abc.Sequence[int], arg3: int, arg4: bool, /) -> object
    """

def restoration_extra_interpolate(*args, **kwargs) -> Any:
    """
    restoration_extra_interpolate(image: numpy.ndarray, spatial_rank: int) -> numpy.ndarray
    """

def restoration_extra_interpolate_phase(*args, **kwargs) -> Any:
    """
    restoration_extra_interpolate_phase(image: numpy.ndarray, phase: collections.abc.Sequence[int], stride: int) -> numpy.ndarray
    """

def restoration_extra_roll(*args, **kwargs) -> Any:
    """
    restoration_extra_roll(input: numpy.ndarray, shift: collections.abc.Sequence[int], accumulator: object | None = None, inverse: bool = False) -> numpy.ndarray
    """

def sift(*args, **kwargs) -> Any:
    """
    sift(image: numpy.ndarray, upsampling: int, n_octaves: int, n_scales: int, sigma_min: float, sigma_in: float, c_dog: float, c_edge: float, n_bins: int, lambda_ori: float, c_max: float, lambda_descr: float, n_hist: int, n_ori: int, describe: bool, stored: object | None) -> object
    """

def slic_accept_image(*args, **kwargs) -> Any:
    """slic_accept_image(image: numpy.ndarray, spatial_rank: int) -> bool"""

def slic_grid(*args, **kwargs) -> Any:
    """
    slic_grid(image: numpy.ndarray, spatial_rank: int, n_segments: int, compactness: float, max_num_iter: int, spacing: collections.abc.Sequence[float], enforce_connectivity: bool, min_size_factor: float, max_size_factor: float, slic_zero: bool, start_label: int, prepared: bool = False, planar: bool = False) -> object
    """

def thin_plate_spline_fit(*args, **kwargs) -> Any:
    """
    thin_plate_spline_fit(src: numpy.ndarray, dst: numpy.ndarray) -> object
    """

def thin_plate_spline_apply(*args, **kwargs) -> Any:
    """
    thin_plate_spline_apply(src: numpy.ndarray, weights: numpy.ndarray, coords: numpy.ndarray) -> object
    """

def warp_sample(*args, **kwargs) -> Any:
    """
    warp_sample(image: numpy.ndarray, shape: collections.abc.Sequence[int], mapping: int, params: collections.abc.Sequence[float], order: int, border: int, cval: float, clip: bool, preserve_range: bool, legacy_reflect: bool, mapped: object | None = None, round_clip_cval: bool = True) -> object
    """

def warp_coordinates(*args, **kwargs) -> Any:
    """
    warp_coordinates(arg0: collections.abc.Sequence[int], arg1: collections.abc.Sequence[float], arg2: bool, /) -> object
    """

def warp_matrix_storage(*args, **kwargs) -> Any:
    """warp_matrix_storage(matrix: numpy.ndarray) -> bool"""

def watershed_check_storage(*args, **kwargs) -> Any:
    """watershed_check_storage(array: numpy.ndarray) -> None"""

def watershed(*args, **kwargs) -> Any:
    """
    watershed(image: numpy.ndarray, markers: numpy.ndarray, mask: object | None = None, compactness: float = 0.0, watershed_line: bool = False, padding: object | None = None, neighbors: object | None = None) -> numpy.ndarray
    """

def li_prepare(*args, **kwargs) -> Any:
    """li_prepare(arg: numpy.ndarray, /) -> slimcv._core._LiImage"""

def threshold_li_fast(*args, **kwargs) -> Any:
    """
    threshold_li_fast(image: numpy.ndarray, has_tolerance: bool, tolerance: object | None, has_guess: bool, guess: object | None, can_run: bool, reduction_block: int = 0) -> tuple
    """

def threshold_li_default(*args, **kwargs) -> Any:
    """
    threshold_li_default(image: numpy.ndarray, reduction_block: int = 0) -> object
    """

def hysteresis_minimum(*args, **kwargs) -> Any:
    """
    hysteresis_minimum(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> numpy.ndarray
    """

def hysteresis_greater(*args, **kwargs) -> Any:
    """
    hysteresis_greater(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> numpy.ndarray
    """

def hysteresis_connect(*args, **kwargs) -> Any:
    """
    hysteresis_connect(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> numpy.ndarray
    """

def median_filter(*args, **kwargs) -> Any:
    """
    median_filter(arg0: numpy.ndarray, arg1: numpy.dtype, arg2: collections.abc.Sequence[int], arg3: collections.abc.Sequence[collections.abc.Sequence[int]], arg4: int, arg5: int, arg6: float, arg7: int, arg8: bool, arg9: bool, arg10: bool, arg11: bool, /) -> tuple
    """

def correlate_sparse(*args, **kwargs) -> Any:
    """
    correlate_sparse(arg0: numpy.ndarray, arg1: collections.abc.Sequence[int], arg2: collections.abc.Sequence[collections.abc.Sequence[int]], arg3: numpy.ndarray, arg4: int, arg5: bool, /) -> tuple
    """

def rank_order(*args, **kwargs) -> Any:
    """rank_order(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> object"""

def match_histograms(*args, **kwargs) -> Any:
    """
    match_histograms(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: numpy.dtype, arg3: bool, arg4: bool, arg5: bool, /) -> tuple
    """

def label_ranks(*args, **kwargs) -> Any:
    """label_ranks(arg0: numpy.ndarray, arg1: int, arg2: bool, /) -> object"""

def label_image_valid(*args, **kwargs) -> Any:
    """label_image_valid(arg0: numpy.ndarray, arg1: bool, /) -> bool"""

def label_saturation(*args, **kwargs) -> Any:
    """label_saturation(arg0: numpy.ndarray, arg1: float, /) -> numpy.ndarray"""

def label_overlay(*args, **kwargs) -> Any:
    """
    label_overlay(arg0: numpy.ndarray, arg1: object | None, arg2: numpy.ndarray, arg3: bool, arg4: float, arg5: float, arg6: float, arg7: bool, arg8: int, arg9: numpy.dtype, /) -> numpy.ndarray
    """

def label_average(*args, **kwargs) -> Any:
    """
    label_average(arg0: numpy.ndarray, arg1: int, arg2: numpy.ndarray, arg3: bool, arg4: numpy.ndarray, arg5: bool, arg6: int, /) -> numpy.ndarray
    """

def contrast(*args, **kwargs) -> Any:
    """contrast(arg0: numpy.ndarray, arg1: object | None, /) -> object"""

def downscale_local_mean(*args, **kwargs) -> Any:
    """
    downscale_local_mean(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: collections.abc.Sequence[int], arg3: object | None, /) -> bool
    """

def distance_metric(*args, **kwargs) -> Any:
    """
    distance_metric(first: numpy.ndarray, second: numpy.ndarray, operation: int, parameters: collections.abc.Sequence[float], wide_trigonometry: bool, promoted_cmc: bool, legacy94: bool = False, scalar_parameter_mask: int = 0, legacy_ciede2000: bool = False, svml_angles: bool = False, runtime_math: bool = False) -> numpy.ndarray
    """

def delta_e76(*args, **kwargs) -> Any:
    """
    delta_e76(first: numpy.ndarray, second: numpy.ndarray, legacy_scalar: bool = False) -> numpy.ndarray
    """

def stain_transform(*args, **kwargs) -> Any:
    """
    stain_transform(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: bool, arg3: bool, arg4: bool, arg5: float, /) -> numpy.ndarray
    """

def perceptual_transform(*args, **kwargs) -> Any:
    """
    perceptual_transform(image: numpy.ndarray, operation: int, white: collections.abc.Sequence[float], uv_reference: object | None = None) -> tuple
    """

def convert(*args, **kwargs) -> Any:
    """convert(image: numpy.ndarray, dtype: numpy.dtype) -> tuple"""

def histogram_u8(*args, **kwargs) -> Any:
    """
    histogram_u8(image: numpy.ndarray, full_range: bool = False, normalize: bool = False, cumulative: bool = False) -> tuple
    """

def equalize_hist(*args, **kwargs) -> Any:
    """equalize_hist(image: numpy.ndarray) -> numpy.ndarray"""

def intensity_bounds(*args, **kwargs) -> Any:
    """intensity_bounds(arg: numpy.ndarray, /) -> tuple"""

def rescale(*args, **kwargs) -> Any:
    """
    rescale(image: numpy.ndarray, imin: float, imax: float, omin: float, omax: float, float_output: bool = False) -> numpy.ndarray
    """

def histogram_edges(*args, **kwargs) -> Any:
    """
    histogram_edges(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> numpy.ndarray
    """

def threshold_logarithms(*args, **kwargs) -> Any:
    """
    threshold_logarithms(arg0: numpy.ndarray, arg1: bool, /) -> numpy.ndarray
    """

def clahe_has_zero(*args, **kwargs) -> Any:
    """clahe_has_zero(arg: numpy.ndarray, /) -> bool"""

def gabor_kernel(*args, **kwargs) -> Any:
    """
    gabor_kernel(arg0: int, arg1: int, arg2: float, arg3: float, arg4: float, arg5: float, arg6: float, arg7: float, arg8: float, arg9: bool, /) -> numpy.ndarray
    """

def clahe(*args, **kwargs) -> Any:
    """
    clahe(arg0: numpy.ndarray, arg1: collections.abc.Sequence[int], arg2: int, arg3: int, arg4: bool, /) -> numpy.ndarray
    """

def threshold_multiotsu(*args, **kwargs) -> Any:
    """
    threshold_multiotsu(arg0: numpy.ndarray, arg1: int, /) -> numpy.ndarray
    """

def threshold_minimum(*args, **kwargs) -> Any:
    """threshold_minimum(arg0: numpy.ndarray, arg1: int, /) -> int"""

def threshold_indices(*args, **kwargs) -> Any:
    """
    threshold_indices(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: str, arg3: bool, arg4: bool, arg5: float, /) -> tuple
    """

def local_threshold(*args, **kwargs) -> Any:
    """
    local_threshold(arg0: numpy.ndarray, arg1: collections.abc.Sequence[int], arg2: str, arg3: float, arg4: float, arg5: bool, arg6: bool, arg7: bool, /) -> numpy.ndarray
    """

def edge_native(*args, **kwargs) -> Any:
    """edge_native(arg: numpy.ndarray, /) -> numpy.ndarray"""

def edge_half(*args, **kwargs) -> Any:
    """edge_half(arg: numpy.ndarray, /) -> numpy.ndarray"""

def farid(*args, **kwargs) -> Any:
    """
    farid(arg0: numpy.ndarray, arg1: collections.abc.Sequence[int], arg2: int, arg3: float, arg4: bool, /) -> numpy.ndarray
    """

def laplace_nd(*args, **kwargs) -> Any:
    """laplace_nd(arg: numpy.ndarray, /) -> numpy.ndarray"""

def edge_apply_mask(*args, **kwargs) -> Any:
    """edge_apply_mask(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> None"""

def small_edge(*args, **kwargs) -> Any:
    """small_edge(arg0: numpy.ndarray, arg1: int, /) -> numpy.ndarray"""

def alpha_array_flags(*args, **kwargs) -> Any:
    """alpha_array_flags(arg: numpy.ndarray, /) -> int"""

def gray_expand(*args, **kwargs) -> Any:
    """
    gray_expand(arg0: numpy.ndarray, arg1: object | None, arg2: int, arg3: numpy.dtype, arg4: object | None, /) -> numpy.ndarray
    """

def rgba_composite(*args, **kwargs) -> Any:
    """
    rgba_composite(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> numpy.ndarray
    """

def gradient(*args, **kwargs) -> Any:
    """
    gradient(image: numpy.ndarray, name: str, axis: int = -1) -> numpy.ndarray
    """

def invert(*args, **kwargs) -> Any:
    """
    invert(image: numpy.ndarray, signed_float: bool = False) -> numpy.ndarray
    """

def integrate(*args, **kwargs) -> Any:
    """
    integrate(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: numpy.ndarray, arg3: numpy.ndarray, /) -> bool
    """

def integral_line(*args, **kwargs) -> Any:
    """integral_line(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> None"""

def integral_image(*args, **kwargs) -> Any:
    """integral_image(arg0: numpy.ndarray, arg1: numpy.dtype, /) -> object"""

def gaussian_difference(*args, **kwargs) -> Any:
    """
    gaussian_difference(arg0: numpy.ndarray, arg1: numpy.ndarray, /) -> numpy.ndarray
    """

def gaussian_unsharp(*args, **kwargs) -> Any:
    """
    gaussian_unsharp(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: float, arg3: bool, arg4: bool, arg5: float, arg6: numpy.dtype, /) -> numpy.ndarray
    """

def adaptive_filter(*args, **kwargs) -> Any:
    """
    adaptive_filter(arg0: numpy.ndarray, arg1: collections.abc.Sequence[int], arg2: collections.abc.Sequence[int], arg3: int, arg4: float, arg5: bool, /) -> numpy.ndarray
    """

def adaptive_offset(*args, **kwargs) -> Any:
    """
    adaptive_offset(arg0: numpy.ndarray, arg1: float, arg2: numpy.dtype, /) -> numpy.ndarray
    """

def morphology_default_2d(*args, **kwargs) -> Any:
    """
    morphology_default_2d(image: numpy.ndarray, erode: bool, mode: int = 0) -> object
    """

def threshold_otsu_result(*args, **kwargs) -> Any:
    """threshold_otsu_result(arg: numpy.ndarray, /) -> tuple"""

def gray2rgb(*args, **kwargs) -> Any:
    """gray2rgb(image: numpy.ndarray) -> numpy.ndarray"""

def threshold_mean(*args, **kwargs) -> Any:
    """threshold_mean(image: numpy.ndarray) -> float"""

def set_num_threads(*args, **kwargs) -> Any:
    """
    set_num_threads(count: int) -> None

    Set the process-wide worker limit for all algorithms. Default is 1 (serial); use >1 to enable parallel work. SIMD is independent.
    """

def get_num_threads(*args, **kwargs) -> Any:
    """
    get_num_threads() -> int

    Return the process-wide configured worker limit.
    """

has_openmp: bool = True

def has_avx2(*args, **kwargs) -> Any:
    """has_avx2() -> bool"""

def rgb2gray(*args, **kwargs) -> Any:
    """rgb2gray(image: numpy.ndarray) -> numpy.ndarray"""

def gaussian_nd(*args, **kwargs) -> Any:
    """
    gaussian_nd(arg0: numpy.ndarray, arg1: list, arg2: collections.abc.Sequence[int], arg3: collections.abc.Sequence[int], arg4: float, arg5: bool, arg6: numpy.dtype, /) -> tuple
    gaussian_nd(arg0: numpy.ndarray, arg1: numpy.ndarray, arg2: int, arg3: float, arg4: bool, arg5: bool, /) -> tuple
    """

def gaussian(*args, **kwargs) -> Any:
    """
    gaussian(image: numpy.ndarray, sigma: float = 1.0, *, mode: str = 'nearest', preserve_range: bool = False, truncate: float = 4.0) -> numpy.ndarray
    """

def sobel(*args, **kwargs) -> Any:
    """sobel(image: numpy.ndarray) -> numpy.ndarray"""

def threshold_otsu(*args, **kwargs) -> Any:
    """threshold_otsu(image: numpy.ndarray) -> int"""
