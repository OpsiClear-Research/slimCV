from __future__ import annotations

from typing import Any, Sequence

class CalibrateResult:
    @property
    def rms(self) -> float: ...
    @property
    def camera_matrix(self) -> Any: ...
    @property
    def dist_coeffs(self) -> Any: ...
    @property
    def rvecs(self) -> Any: ...
    @property
    def tvecs(self) -> Any: ...
    @property
    def converged(self) -> bool: ...
    def __getitem__(self, key: str) -> Any: ...

def project_points(
    points_3d: object,
    rvec: object,
    tvec: object,
    K: object,
    dist_coeffs: object | None = None,
    *,
    model: str = 'pinhole',
    return_jacobian: bool = False,
) -> Any: ...

def undistort_points(
    points: object,
    K: object,
    dist_coeffs: object | None = None,
    *,
    R: object | None = None,
    P: object | None = None,
    model: str = 'pinhole',
    max_iters: int = 15,
    tol: float = 1e-12,
) -> Any: ...

def init_undistort_rectify_map(
    K: object,
    dist_coeffs: object | None,
    R: object | None,
    P: object | None,
    image_shape: Sequence[int],
    *,
    model: str = 'pinhole',
    dtype: object = 'float32',
) -> tuple[Any, Any]: ...

def undistort_image(
    image: object,
    K: object,
    dist_coeffs: object | None = None,
    *,
    new_K: object | None = None,
    model: str = 'pinhole',
    order: int | str = 'linear',
    mode: str = 'constant',
    cval: float = 0.0,
    prefilter: bool = True,
) -> Any: ...

def calibrate_camera(
    object_points: Sequence[object],
    image_points: Sequence[object],
    image_shape: Sequence[int] | None = None,
    *,
    model: str = 'pinhole',
    n_dist: int = 4,
    fix_skew: bool = True,
    max_iters: int = 100,
) -> CalibrateResult: ...

def find_essential_matrix_5pt(
    pts1: object,
    pts2: object,
    K1: object | None = None,
    K2: object | None = None,
    *,
    threshold: float | None = None,
    confidence: float = 0.99,
    max_iterations: int = 1000,
    method: str = 'magsac++',
    sampler: str = 'prosac',
    seed: int = 42,
    return_all_candidates: bool = False,
) -> Any: ...

def find_fundamental_matrix_7pt(
    pts1: object,
    pts2: object,
    *,
    threshold: float = 1.0,
    confidence: float = 0.99,
    max_iterations: int = 2000,
    method: str = 'magsac++',
    sampler: str = 'prosac',
    seed: int = 42,
    return_all_candidates: bool = False,
) -> Any: ...

def recover_pose(
    E: object,
    pts1: object,
    pts2: object,
    K1: object | None = None,
    K2: object | None = None,
    *,
    mask: object | None = None,
    distance_thresh: float = 50.0,
) -> tuple[int, Any, Any, Any]: ...

def solve_pnp_p3p(
    object_points: object,
    image_points: object,
    K: object,
    dist_coeffs: object | None = None,
    *,
    model: str = 'pinhole',
    use_ransac: bool = True,
    threshold: float = 3.0,
    confidence: float = 0.99,
    max_iterations: int = 1000,
    method: str = 'magsac++',
    sampler: str = 'prosac',
    seed: int = 42,
    return_all_candidates: bool = False,
) -> tuple[Any, ...]: ...

def solve_pnp_sqpnp(
    object_points: object,
    image_points: object,
    K: object,
    dist_coeffs: object | None = None,
    *,
    model: str = 'pinhole',
    weights: object | None = None,
) -> tuple[Any, Any]: ...

def triangulate_points(
    P1: object,
    P2: object,
    pts1: object,
    pts2: object,
) -> Any: ...

def triangulate_points_nview(
    Ps: object,
    points: object,
    weights: object | None = None,
) -> Any: ...

def so3_exp(w: object) -> Any: ...

def so3_log(R: object) -> Any: ...

def se3_exp(xi: object) -> Any: ...

def se3_log(T: object) -> Any: ...

def stereo_rectify(
    K1: object,
    dist1: object | None,
    K2: object,
    dist2: object | None,
    image_size: Sequence[int],
    R: object,
    t: object,
    flags: int = 1,
    alpha: float = -1.0,
) -> tuple[Any, Any, Any, Any, Any]: ...

def stereo_rectify_uncalibrated(
    points1: object,
    points2: object,
    F: object,
    image_size: Sequence[int],
    threshold: float = 5.0,
) -> tuple[Any, Any]: ...

def stereo_bm(
    left: object,
    right: object,
    num_disparities: int = 64,
    block_size: int = 11,
    min_disparity: int = 0,
    uniqueness_ratio: int = 15,
    speckle_window_size: int = 100,
    speckle_range: int = 2,
    prefilter_cap: int = 31,
) -> Any: ...

def stereo_sgm(
    left: object,
    right: object,
    min_disparity: int = 0,
    num_disparities: int = 64,
    P1: int = 10,
    P2: int = 120,
    census_radius: int = 2,
    mode: str = 'sgm_8path',
    uniqueness_ratio: int = 10,
    disp12_max_diff: int = 1,
    speckle_window_size: int = 100,
    speckle_range: int = 2,
) -> Any: ...

def filter_disparity_wls(
    disparity: object,
    guide: object,
    lambda_reg: float = 8000.0,
    sigma_color: float = 1.5,
    min_disparity: int = 0,
) -> Any: ...

def reproject_image_to_3d(
    disparity: object,
    Q: object,
    handle_missing_values: bool = False,
    min_disparity: int = 0,
) -> Any: ...

def bundle_adjust(
    rvecs: object,
    tvecs: object,
    K: object,
    dist_coeffs: object,
    points_3d: object,
    obs_cam_idx: object,
    obs_pt_idx: object,
    obs_uv: object,
    *,
    model: str = 'pinhole',
    fixed_cams: int = 1,
    optimize_intrinsics: bool = False,
    optimize_distortion: bool = False,
    loss: str = 'huber',
    f_scale: float = 1.0,
    max_iters: int = 50,
) -> dict[str, Any]: ...

class PoseGraphResult:
    @property
    def poses(self) -> Any: ...
    @property
    def scales(self) -> Any: ...
    @property
    def initial_cost(self) -> float: ...
    @property
    def final_cost(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    def __getitem__(self, key: str) -> Any: ...

def optimize_pose_graph(
    init_poses: object,
    edges: object,
    relative_poses: object,
    information: object | None = None,
    mode: str = 'se3',
    fixed_nodes: object | None = None,
    loss: str = 'huber',
    f_scale: float = 1.0,
    max_iters: int = 50,
    tol: float = 1e-9,
) -> PoseGraphResult: ...

def project_points_omni(
    points_3d: object,
    rvec: object,
    tvec: object,
    K: object,
    xi: float,
    dist_coeffs: object | None = None,
    return_jacobian: bool = False,
) -> Any: ...

def undistort_points_omni(
    points_2d: object,
    K: object,
    xi: float,
    dist_coeffs: object | None = None,
    max_iters: int = 20,
    tol: float = 1e-12,
) -> Any: ...

def calibrate_camera_omni(
    object_points_list: object,
    image_points_list: object,
    image_size: tuple[int, int],
    init_K: object | None = None,
    init_xi: float = 1.0,
    max_iters: int = 100,
) -> dict[str, Any]: ...

def calibrate_hand_eye(
    R_gripper2base: object,
    t_gripper2base: object,
    R_target2cam: object,
    t_target2cam: object,
    method: str = 'tsai',
) -> tuple[Any, Any]: ...

def detect_charuco_corners(
    image: object,
    marker_corners: object,
    marker_ids: object,
    squares_x: int,
    squares_y: int,
    square_length: float,
    marker_length: float,
    subpix_win: int = 3,
) -> tuple[Any, Any]: ...

def estimate_pose_charuco_board(
    charuco_corners: object,
    charuco_ids: object,
    squares_x: int,
    squares_y: int,
    square_length: float,
    marker_length: float,
    K: object,
    dist_coeffs: object | None = None,
) -> tuple[bool, Any, Any, Any]: ...

class ImuPreintegrator:
    def __init__(
        self,
        gyro_noise: float = 0.01,
        accel_noise: float = 0.1,
        bias_walk_gyro: float = 1e-4,
        bias_walk_accel: float = 1e-3,
        bias_gyro: object | None = None,
        bias_accel: object | None = None,
        gravity: object | None = None,
    ) -> None: ...
    def integrate(self, gyro: object, accel: object, dt: float) -> None: ...
    def integrate_batch(self, gyros: object, accels: object, dts: object) -> None: ...
    def predict(self, R_i: object, p_i: object, v_i: object, dbg: object | None = None, dba: object | None = None) -> tuple[Any, Any, Any]: ...
    def residual(self, R_i: object, p_i: object, v_i: object, R_j: object, p_j: object, v_j: object, dbg: object | None = None, dba: object | None = None) -> Any: ...
    def jacobians(self) -> dict[str, Any]: ...
    def reset(self, bias_gyro: object | None = None, bias_accel: object | None = None) -> None: ...
    @property
    def delta_R(self) -> Any: ...
    @property
    def delta_p(self) -> Any: ...
    @property
    def delta_v(self) -> Any: ...
    @property
    def dt_sum(self) -> float: ...
    @property
    def covariance(self) -> Any: ...

class SfmResult:
    @property
    def poses(self) -> Any: ...
    @property
    def points3d(self) -> Any: ...
    @property
    def camera_indices(self) -> Any: ...
    @property
    def point_indices(self) -> Any: ...
    @property
    def registered_views(self) -> Any: ...
    @property
    def reproj_rmse(self) -> float: ...
    def __getitem__(self, key: str) -> Any: ...

def project_points_fisheye(object_points: object, rvec: object, tvec: object, K: object, D: object | None = None) -> Any: ...

def undistort_points_fisheye(distorted: object, K: object, D: object | None = None, R: object | None = None, P: object | None = None, max_iters: int = 15) -> Any: ...

def calibrate_camera_fisheye(object_points_list: object, image_points_list: object, image_size: tuple[int, int], D: object | None = None, flags: int = 0) -> Any: ...

def calibrate_stereo(
    object_points_list: object,
    image_points_1: object,
    image_points_2: object,
    K1: object,
    D1: object,
    K2: object,
    D2: object,
    image_size: tuple[int, int],
    fix_intrinsics: bool = True,
) -> tuple[float, Any, Any, Any, Any, Any, Any, Any, Any]: ...

def reconstruct_sfm(
    K: object,
    keypoints_list: object,
    pairwise_matches: object,
    max_reproj_err: float = 4.0,
    min_inliers: int = 12,
    ba_iters: int = 30,
) -> SfmResult: ...

def direct_align_se3(
    rgb0: object,
    depth0: object,
    rgb1: object,
    depth1: object,
    K: object,
    init_T: object | None = None,
    max_iters: int = 20,
    min_depth: float = 0.05,
    max_depth: float = 10.0,
) -> tuple[Any, float, int]: ...

def stereo_patchmatch(
    left: object,
    right: object,
    max_disparity: int = 64,
    patch_radius: int = 7,
    iterations: int = 3,
    gamma: float = 10.0,
    alpha: float = 0.9,
    tau_col: float = 10.0,
    tau_grad: float = 2.0,
) -> tuple[Any, Any]: ...

__all__: list = [
    'CalibrateResult',
    'project_points',
    'undistort_points',
    'init_undistort_rectify_map',
    'undistort_image',
    'calibrate_camera',
    'find_essential_matrix_5pt',
    'find_fundamental_matrix_7pt',
    'recover_pose',
    'solve_pnp_p3p',
    'solve_pnp_sqpnp',
    'triangulate_points',
    'triangulate_points_nview',
    'so3_exp',
    'so3_log',
    'se3_exp',
    'se3_log',
    'stereo_rectify',
    'stereo_rectify_uncalibrated',
    'stereo_bm',
    'stereo_sgm',
    'filter_disparity_wls',
    'reproject_image_to_3d',
    'bundle_adjust',
    'PoseGraphResult',
    'optimize_pose_graph',
    'project_points_omni',
    'undistort_points_omni',
    'calibrate_camera_omni',
    'calibrate_hand_eye',
    'detect_charuco_corners',
    'estimate_pose_charuco_board',
    'ImuPreintegrator',
    'SfmResult',
    'project_points_fisheye',
    'undistort_points_fisheye',
    'calibrate_camera_fisheye',
    'calibrate_stereo',
    'reconstruct_sfm',
    'direct_align_se3',
    'stereo_patchmatch',
]
