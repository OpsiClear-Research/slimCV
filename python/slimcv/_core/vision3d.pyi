import numpy as np
from numpy.typing import NDArray
from typing import Any, overload

class IcpResult:
    @property
    def transformation(self) -> NDArray[np.float64]: ...
    @property
    def fitness(self) -> float: ...
    @property
    def inlier_rmse(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    def __getitem__(self, key: str, /) -> object: ...
    def __contains__(self, key: str, /) -> bool: ...
    def keys(self) -> list[str]: ...
    def get(self, key: str, default: object = None) -> object: ...

@overload
def voxel_downsample(
    points: object,
    voxel_size: float,
    *,
    normals: None = None,
    colors: None = None,
) -> NDArray[np.float64]: ...

@overload
def voxel_downsample(
    points: object,
    voxel_size: float,
    *,
    normals: object,
    colors: None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

@overload
def voxel_downsample(
    points: object,
    voxel_size: float,
    *,
    normals: None = None,
    colors: object,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

@overload
def voxel_downsample(
    points: object,
    voxel_size: float,
    *,
    normals: object,
    colors: object,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

def remove_statistical_outliers(
    points: object,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...

def remove_radius_outliers(
    points: object,
    nb_points: int = 8,
    radius: float = 0.05,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...

def estimate_normals(
    points: object,
    *,
    radius: float | None = None,
    max_nn: int = 30,
    orient_consistent: bool = False,
    k_mst: int = 15,
) -> NDArray[np.float64]: ...

def icp_point_to_point(
    source: object,
    target: object,
    *,
    init_transform: object | None = None,
    max_correspondence_distance: float = 1.0,
    max_iters: int = 50,
    tolerance: float = 1e-8,
    robust_loss: str = 'linear',
    robust_scale: float = 1.0,
) -> IcpResult: ...

def icp_point_to_plane(
    source: object,
    target: object,
    target_normals: object,
    *,
    init_transform: object | None = None,
    max_correspondence_distance: float = 1.0,
    max_iters: int = 50,
    tolerance: float = 1e-8,
    robust_loss: str = 'huber',
    robust_scale: float = 0.1,
) -> IcpResult: ...

class TSDFVolume:
    def __init__(self, voxel_size: float = 0.02, sdf_trunc: float = 0.06, block_size: int = 8) -> None: ...
    def integrate(self, depth: object, K: object, pose: object, *, rgb: object | None = None, depth_scale: float = 1.0, depth_trunc: float = 5.0) -> None: ...
    def extract_mesh(self) -> tuple[Any, ...]: ...
    def extract_point_cloud(self) -> NDArray[np.float64]: ...
    @property
    def num_blocks(self) -> int: ...

class MeshBVH:
    def __init__(self, verts: object, faces: object) -> None: ...
    def intersect_rays(self, origins: object, directions: object) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]: ...
    def closest_points(self, queries: object) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]: ...
    def signed_distance(self, queries: object) -> NDArray[np.float64]: ...

def mesh_volume(verts: object, faces: object) -> float: ...
def mesh_normals(verts: object, faces: object) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def mesh_decimate_qem(verts: object, faces: object, target_faces: int, *, boundary_weight: float = 10.0) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
def mesh_smooth_taubin(verts: object, faces: object, *, iterations: int = 10, lam: float = 0.5, mu: float = -0.53) -> NDArray[np.float64]: ...
def read_ply(source: object) -> dict[str, Any]: ...
def write_ply(path_or_none: object, verts: object, *, faces: object | None = None, normals: object | None = None, colors: object | None = None, binary: bool = True) -> bytes | None: ...
def read_obj(source: object) -> dict[str, Any]: ...
def write_obj(path_or_none: object, verts: object, faces: object, *, normals: object | None = None) -> str | None: ...

def poisson_surface_reconstruction(points: object, normals: object, depth: int = 6, point_weight: float = 4.0, scale: float = 1.1) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]: ...
def ball_pivoting_mesh(points: object, normals: object, radii: object) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
def patchmatch_mvs(images: object, intrinsics: object, poses: object, depth_min: float, depth_max: float, ref_index: int = 0, window_radius: int = 3, iterations: int = 3, geometric_consistency: bool = True) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def compute_fpfh(points: object, normals: object, radius: float = 0.05, max_nn: int = 100) -> NDArray[np.float64]: ...
def register_global_ransac(source: object, target: object, source_fpfh: object, target_fpfh: object, distance_threshold: float = 0.05, ransac_n: int = 3, max_iterations: int = 4000, mutual_filter: bool = True, seed: int = 0) -> Any: ...
def colored_icp(source: object, target: object, source_colors: object, target_colors: object, max_correspondence_distance: float = 0.05, init: object | None = None, lambda_geometric: float = 0.968, max_iterations: int = 50, relative_fitness: float = 1e-6, relative_rmse: float = 1e-6, source_normals: object | None = None, target_normals: object | None = None) -> Any: ...
def register_ndt(source: object, target: object, resolution: float = 0.5, init: object | None = None, max_iterations: int = 35, step_size: float = 0.1, outlier_ratio: float = 0.55, relative_eps: float = 1e-6) -> Any: ...
def mesh_geodesic_distance(verts: object, faces: object, source_vertices: object, time_scale: float = 1.0) -> NDArray[np.float64]: ...
def mesh_remesh_isotropic(verts: object, faces: object, target_edge_length: float, iterations: int = 5) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
def mesh_fill_holes(verts: object, faces: object, max_boundary_edges: int = 64) -> tuple[NDArray[np.float64], NDArray[np.int64]]: ...
def mesh_parameterize_lscm(verts: object, faces: object) -> NDArray[np.float64]: ...
def rasterize_gaussians_3d(means: object, scales: object, quats: object, opacities: object, colors: object, viewmat: object, K: object, height: int, width: int, bg_color: object = (0.0, 0.0, 0.0), near_plane: float = 0.05, eps2d: float = 0.3) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]: ...
def rasterize_gaussians_3d_backward(means: object, scales: object, quats: object, opacities: object, colors: object, viewmat: object, K: object, height: int, width: int, d_image: object, d_depth: object | None = None, d_alpha: object | None = None, bg_color: object = (0.0, 0.0, 0.0), near_plane: float = 0.05, eps2d: float = 0.3) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

__all__: list = [
    'IcpResult',
    'voxel_downsample',
    'remove_statistical_outliers',
    'remove_radius_outliers',
    'estimate_normals',
    'icp_point_to_point',
    'icp_point_to_plane',
    'TSDFVolume',
    'MeshBVH',
    'mesh_volume',
    'mesh_normals',
    'mesh_decimate_qem',
    'mesh_smooth_taubin',
    'read_ply',
    'write_ply',
    'read_obj',
    'write_obj',
    'poisson_surface_reconstruction',
    'ball_pivoting_mesh',
    'patchmatch_mvs',
    'compute_fpfh',
    'register_global_ransac',
    'colored_icp',
    'register_ndt',
    'mesh_geodesic_distance',
    'mesh_remesh_isotropic',
    'mesh_fill_holes',
    'mesh_parameterize_lscm',
    'rasterize_gaussians_3d',
    'rasterize_gaussians_3d_backward',
]
