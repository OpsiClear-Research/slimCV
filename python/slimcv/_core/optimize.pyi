class OptimizeResult:
    @property
    def x(self) -> object: ...
    @property
    def cost(self) -> float: ...
    @property
    def grad_norm(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def nit(self) -> int: ...
    @property
    def nfev(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def success(self) -> bool: ...
    def __getitem__(self, key: str, /) -> object: ...

class BundleAdjustResult:
    @property
    def cam_poses(self) -> object: ...
    @property
    def points_3d(self) -> object: ...
    @property
    def initial_rmse(self) -> float: ...
    @property
    def final_rmse(self) -> float: ...
    @property
    def cost(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def nit(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def success(self) -> bool: ...
    def __getitem__(self, key: str, /) -> object: ...

def least_squares(
    fun: object,
    x0: object,
    jac: object | None = None,
    bounds: object | None = None,
    loss: str = 'linear',
    f_scale: float = 1.0,
    ftol: float = 1e-10,
    xtol: float = 1e-10,
    gtol: float = 1e-10,
    max_nfev: int = 200,
) -> OptimizeResult: ...

def minimize_lbfgs(
    fun_and_grad: object,
    x0: object,
    bounds: object | None = None,
    m: int = 10,
    gtol: float = 1e-8,
    max_iter: int = 200,
    jac: object = True,
    ftol: float = 1e-12,
) -> OptimizeResult: ...

def schur_bundle_adjust(
    cam_poses: object,
    points_3d: object,
    obs_cam_idx: object,
    obs_pt_idx: object,
    obs_uv: object,
    intrinsics: object,
    *,
    fixed_cams: int = 1,
    loss: str = 'huber',
    f_scale: float = 1.0,
    max_iters: int = 50,
) -> BundleAdjustResult: ...

__all__: list = ['OptimizeResult', 'BundleAdjustResult', 'least_squares', 'minimize_lbfgs', 'schur_bundle_adjust']
