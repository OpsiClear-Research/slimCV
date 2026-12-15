import { isOptionsObject } from '../helpers.js';
import {
  HeapNDArray,
  NDArray,
  asNDArray,
  readOutputArray,
  readOutputArrayList,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
} from '../ndarray.js';
import { AnyTypedArray, BorderMode, SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export class CalibrateResult {
  rms!: number;
  camera_matrix!: NDArray;
  dist_coeffs!: NDArray;
  rvecs!: NDArray;
  tvecs!: NDArray;
  converged!: boolean;

  constructor(fields: {
    rms: number;
    camera_matrix: NDArray;
    dist_coeffs: NDArray;
    rvecs: NDArray;
    tvecs: NDArray;
    converged: boolean;
  }) {
    Object.assign(this, fields);
  }
}

export interface StereoRectifyOptions {
  flags?: number;
  alpha?: number;
}

export interface StereoBmOptions {
  num_disparities?: number;
  block_size?: number;
  min_disparity?: number;
  uniqueness_ratio?: number;
  speckle_window_size?: number;
  speckle_range?: number;
  prefilter_cap?: number;
}

export interface StereoSgmOptions {
  min_disparity?: number;
  num_disparities?: number;
  P1?: number;
  P2?: number;
  census_radius?: number;
  mode?: 'sgm_8path' | 'sgm_4path' | 'sgm_5path' | string;
  uniqueness_ratio?: number;
  disp12_max_diff?: number;
  speckle_window_size?: number;
  speckle_range?: number;
}

export interface BundleAdjustOptions {
  model?: 'pinhole' | 'fisheye';
  fixed_cams?: number;
  optimize_intrinsics?: boolean;
  optimize_distortion?: boolean;
  loss?: 'linear' | 'huber' | 'cauchy' | 'soft_l1' | 'arctan' | string;
  f_scale?: number;
  max_iters?: number;
}

export interface BundleAdjustResult {
  rvecs: NDArray;
  tvecs: NDArray;
  K: NDArray;
  dist_coeffs: NDArray;
  points_3d: NDArray;
  initial_rmse: number;
  final_rmse: number;
  iterations: number;
  converged: boolean;
}

export interface PoseGraphResultFields {
  poses: NDArray;
  scales: NDArray;
  initial_cost: number;
  final_cost: number;
  iterations: number;
  converged: boolean;
}

export class PoseGraphResult {
  poses!: NDArray;
  scales!: NDArray;
  initial_cost!: number;
  final_cost!: number;
  iterations!: number;
  converged!: boolean;

  constructor(fields: PoseGraphResultFields);
  constructor(
    poses: NDArray,
    scales: NDArray,
    initial_cost: number,
    final_cost: number,
    iterations: number,
    converged: boolean,
  );
  constructor(
    fieldsOrPoses: PoseGraphResultFields | NDArray,
    scales?: NDArray,
    initial_cost?: number,
    final_cost?: number,
    iterations?: number,
    converged?: boolean,
  ) {
    if (
      !(fieldsOrPoses instanceof NDArray) &&
      !(fieldsOrPoses instanceof HeapNDArray) &&
      typeof fieldsOrPoses === 'object' &&
      fieldsOrPoses !== null &&
      'poses' in fieldsOrPoses
    ) {
      Object.assign(this, fieldsOrPoses);
    } else {
      this.poses = fieldsOrPoses as NDArray;
      this.scales = scales!;
      this.initial_cost = initial_cost!;
      this.final_cost = final_cost!;
      this.iterations = iterations!;
      this.converged = converged!;
    }
  }
}

export interface OptimizePoseGraphOptions {
  information?: ArrayInput | null;
  mode?: 'se3' | 'sim3' | string;
  fixed_nodes?: ArrayInput | null;
  loss?: 'linear' | 'huber' | 'cauchy' | 'soft_l1' | 'arctan' | 'tukey' | 'trivial' | string;
  f_scale?: number;
  max_iters?: number;
  tol?: number;
}

export interface CalibrateOmniResult {
  K: NDArray;
  xi: number;
  dist_coeffs: NDArray;
  rvecs: NDArray;
  tvecs: NDArray;
  rmse: number;
  converged: boolean;
}

export interface UndistortPointsFisheyeOptions {
  D?: ArrayInput | null;
  R?: ArrayInput | null;
  P?: ArrayInput | null;
  max_iters?: number;
}

export interface CalibrateCameraFisheyeOptions {
  D?: ArrayInput | null;
  flags?: number;
}

export interface CalibrateStereoOptions {
  fix_intrinsics?: boolean;
}

export interface ImuPreintegratorOptions {
  gyro_noise?: number;
  accel_noise?: number;
  bias_walk_gyro?: number;
  bias_walk_accel?: number;
  bias_gyro?: ArrayInput | null;
  bias_accel?: ArrayInput | null;
  gravity?: ArrayInput | null;
}

export interface ImuBiasDeltaOptions {
  dbg?: ArrayInput | null;
  dba?: ArrayInput | null;
}

export interface ImuJacobiansResult {
  dR_dbg: NDArray;
  dv_dba: NDArray;
  dv_dbg: NDArray;
  dp_dba: NDArray;
  dp_dbg: NDArray;
}

export interface SfmResultFields {
  poses: NDArray;
  points3d: NDArray;
  camera_indices: NDArray;
  point_indices: NDArray;
  registered_views: NDArray;
  reproj_rmse: number;
}

export class SfmResult {
  poses!: NDArray;
  points3d!: NDArray;
  camera_indices!: NDArray;
  point_indices!: NDArray;
  registered_views!: NDArray;
  reproj_rmse!: number;

  constructor(fields: SfmResultFields) {
    Object.assign(this, fields);
  }
}

export type PairwiseMatchEntry =
  | readonly [number, number, ArrayInput]
  | { view_i: number; view_j: number; matches: ArrayInput };

export interface ReconstructSfmOptions {
  max_reproj_err?: number;
  min_inliers?: number;
  ba_iters?: number;
}

export interface DirectAlignSe3Options {
  init_T?: ArrayInput | null;
  max_iters?: number;
  min_depth?: number;
  max_depth?: number;
}

export interface StereoPatchMatchOptions {
  max_disparity?: number;
  patch_radius?: number;
  iterations?: number;
  gamma?: number;
  alpha?: number;
  tau_col?: number;
  tau_grad?: number;
}

interface WasmImuPreintegratorHandle {
  integrate(
    gPtr: number, gDt: number, gSh: any,
    aPtr: number, aDt: number, aSh: any,
    dt: number,
  ): void;
  integrate_batch(
    gPtr: number, gDt: number, gSh: any,
    aPtr: number, aDt: number, aSh: any,
    dtPtr: number, dtDt: number, dtSh: any,
  ): void;
  predict(
    rPtr: number, rDt: number, rSh: any,
    pPtr: number, pDt: number, pSh: any,
    vPtr: number, vDt: number, vSh: any,
    dbgPtr: number, dbgDt: number, dbgSh: any, hasDbg: boolean,
    dbaPtr: number, dbaDt: number, dbaSh: any, hasDba: boolean,
  ): { R: any; p: any; v: any };
  residual(
    riPtr: number, riDt: number, riSh: any,
    piPtr: number, piDt: number, piSh: any,
    viPtr: number, viDt: number, viSh: any,
    rjPtr: number, rjDt: number, rjSh: any,
    pjPtr: number, pjDt: number, pjSh: any,
    vjPtr: number, vjDt: number, vjSh: any,
    dbgPtr: number, dbgDt: number, dbgSh: any, hasDbg: boolean,
    dbaPtr: number, dbaDt: number, dbaSh: any, hasDba: boolean,
  ): any;
  jacobians(): { dR_dbg: any; dv_dba: any; dv_dbg: any; dp_dba: any; dp_dbg: any };
  reset(
    bgPtr: number, bgDt: number, bgSh: any, hasBg: boolean,
    baPtr: number, baDt: number, baSh: any, hasBa: boolean,
  ): void;
  readonly delta_R: any;
  readonly delta_p: any;
  readonly delta_v: any;
  readonly dt_sum: number;
  readonly covariance: any;
  delete(): void;
}

type WasmExt = SlimCVWasmModule & {
  calib3d_ImuPreintegrator: {
    new (
      gyroNoise: number,
      accelNoise: number,
      biasWalkGyro: number,
      biasWalkAccel: number,
      bgPtr: number, bgDt: number, bgSh: any, hasBg: boolean,
      baPtr: number, baDt: number, baSh: any, hasBa: boolean,
      gPtr: number, gDt: number, gSh: any, hasG: boolean,
    ): WasmImuPreintegratorHandle;
  };
  calib3d_project_points_fisheye(
    ptsPtr: number, ptsDt: number, ptsSh: any,
    rvecPtr: number, rvecDt: number, rvecSh: any,
    tvecPtr: number, tvecDt: number, tvecSh: any,
    kPtr: number, kDt: number, kSh: any,
    dPtr: number, dDt: number, dSh: any, hasD: boolean,
  ): any;
  calib3d_undistort_points_fisheye(
    ptsPtr: number, ptsDt: number, ptsSh: any,
    kPtr: number, kDt: number, kSh: any,
    dPtr: number, dDt: number, dSh: any, hasD: boolean,
    rPtr: number, rDt: number, rSh: any, hasR: boolean,
    pPtr: number, pDt: number, pSh: any, hasP: boolean,
    maxIters: number,
  ): any;
  calib3d_calibrate_camera_fisheye(
    objPtr: number, objDt: number, objSh: any,
    imgPtr: number, imgDt: number, imgSh: any,
    cntPtr: number, cntDt: number, cntSh: any,
    imgW: number, imgH: number,
    dPtr: number, dDt: number, dSh: any, hasD: boolean,
    flags: number,
  ): {
    rms: number;
    camera_matrix: any;
    dist_coeffs: any;
    rvecs: any;
    tvecs: any;
    converged: boolean;
  };
  calib3d_calibrate_stereo(
    objPtr: number, objDt: number, objSh: any,
    i1Ptr: number, i1Dt: number, i1Sh: any,
    i2Ptr: number, i2Dt: number, i2Sh: any,
    cntPtr: number, cntDt: number, cntSh: any,
    k1Ptr: number, k1Dt: number, k1Sh: any,
    d1Ptr: number, d1Dt: number, d1Sh: any, hasD1: boolean,
    k2Ptr: number, k2Dt: number, k2Sh: any,
    d2Ptr: number, d2Dt: number, d2Sh: any, hasD2: boolean,
    imgW: number, imgH: number,
    fixIntrinsics: boolean,
  ): {
    rms: number;
    K1: any;
    D1: any;
    K2: any;
    D2: any;
    R: any;
    T: any;
    E: any;
    F: any;
    converged: boolean;
  };
  calib3d_reconstruct_sfm(
    kPtr: number, kDt: number, kSh: any,
    kpPtr: number, kpDt: number, kpSh: any,
    kcntPtr: number, kcntDt: number, kcntSh: any,
    pvPtr: number, pvDt: number, pvSh: any,
    mPtr: number, mDt: number, mSh: any,
    mcntPtr: number, mcntDt: number, mcntSh: any,
    maxReprojErr: number,
    minInliers: number,
    baIters: number,
  ): {
    poses: any;
    points3d: any;
    camera_indices: any;
    point_indices: any;
    registered_views: any;
    reproj_rmse: number;
  };
  calib3d_direct_align_se3(
    rgb0Ptr: number, rgb0Dt: number, rgb0Sh: any,
    d0Ptr: number, d0Dt: number, d0Sh: any,
    rgb1Ptr: number, rgb1Dt: number, rgb1Sh: any,
    d1Ptr: number, d1Dt: number, d1Sh: any,
    kPtr: number, kDt: number, kSh: any,
    initPtr: number, initDt: number, initSh: any, hasInit: boolean,
    maxIters: number,
    minDepth: number,
    maxDepth: number,
  ): {
    T_01: any;
    rmse: number;
    valid_pixels: number;
  };
  calib3d_stereo_patchmatch(
    leftPtr: number, leftDt: number, leftSh: any,
    rightPtr: number, rightDt: number, rightSh: any,
    maxDisparity: number,
    patchRadius: number,
    iterations: number,
    gamma: number,
    alpha: number,
    tauCol: number,
    tauGrad: number,
  ): {
    disparity: any;
    normals: any;
  };
};

interface ImuHandleState {
  mod: WasmExt;
  handle: WasmImuPreintegratorHandle | null;
  disposed: boolean;
}

const imuHandleStates = new WeakMap<object, ImuHandleState>();
let activeImuMod: WasmExt | null = null;
let defaultImuMod: WasmExt | null = null;

function takeActiveImuMod(): WasmExt {
  const m = activeImuMod ?? defaultImuMod;
  if (!m) {
    throw new Error('ImuPreintegrator must be instantiated after initializing the SlimCV calib3d module');
  }
  return m;
}

function getAliveImuState(obj: object): { mod: WasmExt; handle: WasmImuPreintegratorHandle } {
  const st = imuHandleStates.get(obj);
  if (!st || st.disposed || !st.handle) {
    throw new Error('ImuPreintegrator has been disposed');
  }
  return { mod: st.mod, handle: st.handle };
}

function disposeImuState(obj: object): void {
  const st = imuHandleStates.get(obj);
  if (st && !st.disposed && st.handle) {
    st.handle.delete();
    st.handle = null;
    st.disposed = true;
  }
}

export class ImuPreintegrator {
  constructor(
    gyroNoiseOrOpts: number | ImuPreintegratorOptions = 0.01,
    accel_noise = 0.1,
    bias_walk_gyro = 1e-4,
    bias_walk_accel = 1e-3,
    biasGyroOrOpts: ArrayInput | { bias_gyro?: ArrayInput | null; bias_accel?: ArrayInput | null; gravity?: ArrayInput | null } | null = null,
    bias_accel: ArrayInput | null = null,
    gravity: ArrayInput | null = null,
  ) {
    let gyro_noise = 0.01;
    let bias_gyro: ArrayInput | null = null;
    if (isPlainOptionsObject(gyroNoiseOrOpts)) {
      const opts = gyroNoiseOrOpts as ImuPreintegratorOptions;
      gyro_noise = opts.gyro_noise ?? 0.01;
      accel_noise = opts.accel_noise ?? 0.1;
      bias_walk_gyro = opts.bias_walk_gyro ?? 1e-4;
      bias_walk_accel = opts.bias_walk_accel ?? 1e-3;
      bias_gyro = opts.bias_gyro ?? null;
      bias_accel = opts.bias_accel ?? null;
      gravity = opts.gravity ?? null;
    } else {
      gyro_noise = gyroNoiseOrOpts;
      if (isPlainOptionsObject(biasGyroOrOpts)) {
        const opts = biasGyroOrOpts as {
          bias_gyro?: ArrayInput | null;
          bias_accel?: ArrayInput | null;
          gravity?: ArrayInput | null;
        };
        bias_gyro = opts.bias_gyro ?? null;
        bias_accel = opts.bias_accel ?? bias_accel;
        gravity = opts.gravity ?? gravity;
      } else {
        bias_gyro = biasGyroOrOpts;
      }
    }

    const wasm = takeActiveImuMod();
    try {
      const handle = withOptionalInputBuffer(wasm, bias_gyro, (bgPtr, bgDt, bgSh, bgArr) =>
        withOptionalInputBuffer(wasm, bias_accel, (baPtr, baDt, baSh, baArr) =>
          withOptionalInputBuffer(wasm, gravity, (gPtr, gDt, gSh, gArr) =>
            new wasm.calib3d_ImuPreintegrator(
              gyro_noise,
              accel_noise,
              bias_walk_gyro,
              bias_walk_accel,
              bgPtr, bgDt, bgSh, bgArr !== null,
              baPtr, baDt, baSh, baArr !== null,
              gPtr, gDt, gSh, gArr !== null,
            ),
          ),
        ),
      );
      imuHandleStates.set(this, { mod: wasm, handle, disposed: false });
    } catch (err) {
      throw translateWasmError(wasm, err);
    }
  }

  integrate(gyro: ArrayInput, accel: ArrayInput, dt: number): void {
    const { mod, handle } = getAliveImuState(this);
    try {
      withInputBuffer(mod, gyro, (gPtr, gDt, gSh) =>
        withInputBuffer(mod, accel, (aPtr, aDt, aSh) => {
          handle.integrate(gPtr, gDt, gSh, aPtr, aDt, aSh, dt);
        }),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  integrate_batch(gyros: ArrayInput, accels: ArrayInput, dts: ArrayInput): void {
    const { mod, handle } = getAliveImuState(this);
    try {
      withInputBuffer(mod, gyros, (gPtr, gDt, gSh) =>
        withInputBuffer(mod, accels, (aPtr, aDt, aSh) =>
          withInputBuffer(mod, dts, (dtPtr, dtDt, dtSh) => {
            handle.integrate_batch(gPtr, gDt, gSh, aPtr, aDt, aSh, dtPtr, dtDt, dtSh);
          }),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  predict(
    R_i: ArrayInput,
    p_i: ArrayInput,
    v_i: ArrayInput,
    dbgOrOpts: ArrayInput | ImuBiasDeltaOptions | null = null,
    dba: ArrayInput | null = null,
  ): [NDArray, NDArray, NDArray] {
    let resolvedDbg: ArrayInput | null = null;
    if (isPlainOptionsObject(dbgOrOpts)) {
      const opts = dbgOrOpts as ImuBiasDeltaOptions;
      resolvedDbg = opts.dbg ?? null;
      dba = opts.dba ?? dba;
    } else {
      resolvedDbg = dbgOrOpts;
    }
    const { mod, handle } = getAliveImuState(this);
    try {
      const res = withInputBuffer(mod, R_i, (rPtr, rDt, rSh) =>
        withInputBuffer(mod, p_i, (pPtr, pDt, pSh) =>
          withInputBuffer(mod, v_i, (vPtr, vDt, vSh) =>
            withOptionalInputBuffer(mod, resolvedDbg, (dbgPtr, dbgDt, dbgSh, dbgArr) =>
              withOptionalInputBuffer(mod, dba, (dbaPtr, dbaDt, dbaSh, dbaArr) =>
                handle.predict(
                  rPtr, rDt, rSh,
                  pPtr, pDt, pSh,
                  vPtr, vDt, vSh,
                  dbgPtr, dbgDt, dbgSh, dbgArr !== null,
                  dbaPtr, dbaDt, dbaSh, dbaArr !== null,
                ),
              ),
            ),
          ),
        ),
      );
      try {
        return [
          readOutputArray(mod, res.R),
          readOutputArray(mod, res.p),
          readOutputArray(mod, res.v),
        ];
      } catch (err) {
        deleteWasmArraysStatic(res.R, res.p, res.v);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  residual(
    R_i: ArrayInput,
    p_i: ArrayInput,
    v_i: ArrayInput,
    R_j: ArrayInput,
    p_j: ArrayInput,
    v_j: ArrayInput,
    dbgOrOpts: ArrayInput | ImuBiasDeltaOptions | null = null,
    dba: ArrayInput | null = null,
  ): NDArray {
    let resolvedDbg: ArrayInput | null = null;
    if (isPlainOptionsObject(dbgOrOpts)) {
      const opts = dbgOrOpts as ImuBiasDeltaOptions;
      resolvedDbg = opts.dbg ?? null;
      dba = opts.dba ?? dba;
    } else {
      resolvedDbg = dbgOrOpts;
    }
    const { mod, handle } = getAliveImuState(this);
    try {
      return withInputBuffer(mod, R_i, (riPtr, riDt, riSh) =>
        withInputBuffer(mod, p_i, (piPtr, piDt, piSh) =>
          withInputBuffer(mod, v_i, (viPtr, viDt, viSh) =>
            withInputBuffer(mod, R_j, (rjPtr, rjDt, rjSh) =>
              withInputBuffer(mod, p_j, (pjPtr, pjDt, pjSh) =>
                withInputBuffer(mod, v_j, (vjPtr, vjDt, vjSh) =>
                  withOptionalInputBuffer(mod, resolvedDbg, (dbgPtr, dbgDt, dbgSh, dbgArr) =>
                    withOptionalInputBuffer(mod, dba, (dbaPtr, dbaDt, dbaSh, dbaArr) =>
                      readOutputArray(
                        mod,
                        handle.residual(
                          riPtr, riDt, riSh,
                          piPtr, piDt, piSh,
                          viPtr, viDt, viSh,
                          rjPtr, rjDt, rjSh,
                          pjPtr, pjDt, pjSh,
                          vjPtr, vjDt, vjSh,
                          dbgPtr, dbgDt, dbgSh, dbgArr !== null,
                          dbaPtr, dbaDt, dbaSh, dbaArr !== null,
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  jacobians(): ImuJacobiansResult {
    const { mod, handle } = getAliveImuState(this);
    try {
      const res = handle.jacobians();
      try {
        return {
          dR_dbg: readOutputArray(mod, res.dR_dbg),
          dv_dba: readOutputArray(mod, res.dv_dba),
          dv_dbg: readOutputArray(mod, res.dv_dbg),
          dp_dba: readOutputArray(mod, res.dp_dba),
          dp_dbg: readOutputArray(mod, res.dp_dbg),
        };
      } catch (err) {
        deleteWasmArraysStatic(res.dR_dbg, res.dv_dba, res.dv_dbg, res.dp_dba, res.dp_dbg);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  reset(
    biasGyroOrOpts: ArrayInput | { bias_gyro?: ArrayInput | null; bias_accel?: ArrayInput | null } | null = null,
    bias_accel: ArrayInput | null = null,
  ): void {
    let resolvedBg: ArrayInput | null = null;
    if (isPlainOptionsObject(biasGyroOrOpts)) {
      const opts = biasGyroOrOpts as { bias_gyro?: ArrayInput | null; bias_accel?: ArrayInput | null };
      resolvedBg = opts.bias_gyro ?? null;
      bias_accel = opts.bias_accel ?? bias_accel;
    } else {
      resolvedBg = biasGyroOrOpts;
    }
    const { mod, handle } = getAliveImuState(this);
    try {
      withOptionalInputBuffer(mod, resolvedBg, (bgPtr, bgDt, bgSh, bgArr) =>
        withOptionalInputBuffer(mod, bias_accel, (baPtr, baDt, baSh, baArr) => {
          handle.reset(
            bgPtr, bgDt, bgSh, bgArr !== null,
            baPtr, baDt, baSh, baArr !== null,
          );
        }),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get delta_R(): NDArray {
    const { mod, handle } = getAliveImuState(this);
    return readOutputArray(mod, handle.delta_R);
  }

  get delta_p(): NDArray {
    const { mod, handle } = getAliveImuState(this);
    return readOutputArray(mod, handle.delta_p);
  }

  get delta_v(): NDArray {
    const { mod, handle } = getAliveImuState(this);
    return readOutputArray(mod, handle.delta_v);
  }

  get dt_sum(): number {
    const { handle } = getAliveImuState(this);
    return Number(handle.dt_sum);
  }

  get covariance(): NDArray {
    const { mod, handle } = getAliveImuState(this);
    return readOutputArray(mod, handle.covariance);
  }

  get isDisposed(): boolean {
    const st = imuHandleStates.get(this);
    return !st || st.disposed;
  }

  dispose(): void {
    disposeImuState(this);
  }

  destroy(): void {
    this.dispose();
  }

  delete(): void {
    this.dispose();
  }
}

function deleteWasmArraysStatic(...arrs: any[]): void {
  for (const a of arrs) {
    try {
      a?.delete?.();
    } catch {
      // ignore cleanup errors
    }
  }
}

function isPlainOptionsObject(v: unknown): v is Record<string, any> {
  return isOptionsObject(v) && !(v instanceof HeapNDArray);
}

function normalizeRemapOrder(order: number | string): number {
  if (typeof order === 'number') return order;
  const key = order.toLowerCase();
  switch (key) {
    case 'nearest': return 0;
    case 'linear':
    case 'bilinear': return 1;
    case 'quadratic': return 2;
    case 'cubic':
    case 'bicubic': return 3;
    case 'quartic': return 4;
    case 'quintic': return 5;
    case 'lanczos':
    case 'lanczos3': return 6;
    default: throw new Error(`Unsupported remap order: ${order}`);
  }
}

export function createCalib3dModule(mod: SlimCVWasmModule) {
  const wasm = mod as WasmExt;
  defaultImuMod = wasm;

  class BoundImuPreintegrator extends ImuPreintegrator {
    constructor(
      gyroNoiseOrOpts: number | ImuPreintegratorOptions = 0.01,
      accel_noise = 0.1,
      bias_walk_gyro = 1e-4,
      bias_walk_accel = 1e-3,
      biasGyroOrOpts: ArrayInput | { bias_gyro?: ArrayInput | null; bias_accel?: ArrayInput | null; gravity?: ArrayInput | null } | null = null,
      bias_accel: ArrayInput | null = null,
      gravity: ArrayInput | null = null,
    ) {
      const prev = activeImuMod;
      activeImuMod = wasm;
      try {
        super(
          gyroNoiseOrOpts,
          accel_noise,
          bias_walk_gyro,
          bias_walk_accel,
          biasGyroOrOpts,
          bias_accel,
          gravity,
        );
      } finally {
        activeImuMod = prev;
      }
    }
  }
  function project_points(
    points_3d: ArrayInput,
    rvec: ArrayInput,
    tvec: ArrayInput,
    K: ArrayInput,
    dist_coeffs: ArrayInput | null = null,
    options: { model?: 'pinhole' | 'fisheye'; return_jacobian?: boolean } = {},
  ): NDArray | [NDArray, NDArray] {
    const { model = 'pinhole', return_jacobian = false } = options;
    try {
      const out = withInputBuffer(mod, points_3d, (pPtr, pDt, pSh) =>
        withInputBuffer(mod, rvec, (rPtr, rDt, rSh) =>
          withInputBuffer(mod, tvec, (tPtr, tDt, tSh) =>
            withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
              withOptionalInputBuffer(mod, dist_coeffs, (dPtr, dDt, dSh, dArr) =>
                readOutputArrayList(
                  mod,
                  mod.calib3d_project_points(
                    pPtr, pDt, pSh,
                    rPtr, rDt, rSh,
                    tPtr, tDt, tSh,
                    kPtr, kDt, kSh,
                    dPtr, dDt, dSh, dArr !== null,
                    model, return_jacobian,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      return return_jacobian ? [out[0], out[1]] : out[0];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function undistort_points(
    points: ArrayInput,
    K: ArrayInput,
    dist_coeffs: ArrayInput | null = null,
    options: {
      R?: ArrayInput | null;
      P?: ArrayInput | null;
      model?: 'pinhole' | 'fisheye';
      max_iters?: number;
      tol?: number;
    } = {},
  ): NDArray {
    const { R = null, P = null, model = 'pinhole', max_iters = 15, tol = 1e-12 } = options;
    try {
      return withInputBuffer(mod, points, (ptPtr, ptDt, ptSh) =>
        withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
          withOptionalInputBuffer(mod, dist_coeffs, (dPtr, dDt, dSh, dArr) =>
            withOptionalInputBuffer(mod, R, (rPtr, rDt, rSh, rArr) =>
              withOptionalInputBuffer(mod, P, (pPtr, pDt, pSh, pArr) =>
                readOutputArray(
                  mod,
                  mod.calib3d_undistort_points(
                    ptPtr, ptDt, ptSh,
                    kPtr, kDt, kSh,
                    dPtr, dDt, dSh, dArr !== null,
                    rPtr, rDt, rSh, rArr !== null,
                    pPtr, pDt, pSh, pArr !== null,
                    model, max_iters, tol,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function init_undistort_rectify_map(
    K: ArrayInput,
    dist_coeffs: ArrayInput | null,
    R: ArrayInput | null,
    P: ArrayInput | null,
    image_shape: [number, number] | number[],
    options: { model?: 'pinhole' | 'fisheye'; dtype?: 'float32' | 'float64' } = {},
  ): [NDArray, NDArray] {
    const { model = 'pinhole', dtype = 'float32' } = options;
    if (!Array.isArray(image_shape) || image_shape.length !== 2) {
      throw new Error('image_shape must be a 2-element [height, width] tuple');
    }
    try {
      const out = withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
        withOptionalInputBuffer(mod, dist_coeffs, (dPtr, dDt, dSh, dArr) =>
          withOptionalInputBuffer(mod, R, (rPtr, rDt, rSh, rArr) =>
            withOptionalInputBuffer(mod, P, (pPtr, pDt, pSh, pArr) =>
              readOutputArrayList(
                mod,
                mod.calib3d_init_undistort_rectify_map(
                  kPtr, kDt, kSh,
                  dPtr, dDt, dSh, dArr !== null,
                  rPtr, rDt, rSh, rArr !== null,
                  pPtr, pDt, pSh, pArr !== null,
                  image_shape[0], image_shape[1], model, dtype,
                ),
              ),
            ),
          ),
        ),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function undistort_image(
    image: ArrayInput,
    K: ArrayInput,
    dist_coeffs: ArrayInput | null = null,
    options: {
      new_K?: ArrayInput | null;
      model?: 'pinhole' | 'fisheye';
      order?: number | string;
      mode?: BorderMode | string;
      cval?: number;
      prefilter?: boolean;
    } = {},
  ): NDArray {
    const {
      new_K = null,
      model = 'pinhole',
      order = 'linear',
      mode = 'constant',
      cval = 0.0,
      prefilter = true,
    } = options;
    const orderCode = normalizeRemapOrder(order);
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iSh) =>
        withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
          withOptionalInputBuffer(mod, dist_coeffs, (dPtr, dDt, dSh, dArr) =>
            withOptionalInputBuffer(mod, new_K, (nkPtr, nkDt, nkSh, nkArr) =>
              readOutputArray(
                mod,
                mod.calib3d_undistort_image(
                  iPtr, iDt, iSh,
                  kPtr, kDt, kSh,
                  dPtr, dDt, dSh, dArr !== null,
                  nkPtr, nkDt, nkSh, nkArr !== null,
                  model, orderCode, mode, cval, prefilter,
                ),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function calibrate_camera(
    object_points: ArrayInput[],
    image_points: ArrayInput[],
    image_shape: [number, number] | null = null,
    options: {
      model?: 'pinhole' | 'fisheye';
      n_dist?: number;
      fix_skew?: boolean;
      max_iters?: number;
    } = {},
  ): CalibrateResult {
    const { model = 'pinhole', n_dist = 4, fix_skew = true, max_iters = 100 } = options;
    if (object_points.length !== image_points.length || object_points.length < 2) {
      throw new Error('Expected matching sequences of at least 2 views');
    }
    const counts = new Float64Array(object_points.length);
    const objChunks: Float64Array[] = [];
    const imgChunks: Float64Array[] = [];
    let totalPts = 0;
    for (let v = 0; v < object_points.length; ++v) {
      const ov = asNDArray(object_points[v]).astype('float64');
      const iv = asNDArray(image_points[v]).astype('float64');
      if (ov.ndim !== 2 || ov.shape[1] !== 3 || iv.ndim !== 2 || iv.shape[1] !== 2 || ov.shape[0] !== iv.shape[0]) {
        throw new Error('Each view must have matching (N, 3) object_points and (N, 2) image_points');
      }
      const n = ov.shape[0];
      counts[v] = n;
      totalPts += n;
      objChunks.push(ov.data as Float64Array);
      imgChunks.push(iv.data as Float64Array);
    }
    const objFlat = new Float64Array(totalPts * 3);
    const imgFlat = new Float64Array(totalPts * 2);
    let oOff = 0;
    let iOff = 0;
    for (let v = 0; v < objChunks.length; ++v) {
      objFlat.set(objChunks[v], oOff);
      imgFlat.set(imgChunks[v], iOff);
      oOff += objChunks[v].length;
      iOff += imgChunks[v].length;
    }
    const objNd = new NDArray(objFlat, [totalPts, 3], 'float64');
    const imgNd = new NDArray(imgFlat, [totalPts, 2], 'float64');
    const imgH = image_shape ? image_shape[0] : 0;
    const imgW = image_shape ? image_shape[1] : 0;

    try {
      const out = withInputBuffer(mod, objNd, (oPtr, oDt, oSh) =>
        withInputBuffer(mod, imgNd, (iPtr, iDt, iSh) =>
          withInputBuffer(mod, counts, (cPtr, cDt, cSh) =>
            readOutputArrayList(
              mod,
              mod.calib3d_calibrate_camera(
                oPtr, oDt, oSh,
                iPtr, iDt, iSh,
                cPtr, cDt, cSh,
                imgH, imgW, model, n_dist, fix_skew, max_iters,
              ),
            ),
          ),
        ),
      );
      return new CalibrateResult({
        rms: Number(out[4].data[0]),
        camera_matrix: out[0],
        dist_coeffs: out[1],
        rvecs: out[2],
        tvecs: out[3],
        converged: Number(out[4].data[1]) !== 0,
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function find_essential_matrix_5pt(
    pts1: ArrayInput,
    pts2: ArrayInput,
    K1: ArrayInput | null = null,
    K2: ArrayInput | null = null,
    options: {
      threshold?: number | null;
      confidence?: number;
      max_iterations?: number;
      method?: string;
      sampler?: string;
      seed?: number;
      return_all_candidates?: boolean;
    } = {},
  ): NDArray | [NDArray, NDArray] {
    const {
      threshold = null,
      confidence = 0.99,
      max_iterations = 1000,
      method = 'magsac++',
      sampler = 'prosac',
      seed = 42,
      return_all_candidates = false,
    } = options;
    const hasK1 = K1 !== null && K1 !== undefined;
    const effThreshold = threshold !== null && threshold !== undefined ? threshold : (hasK1 ? 1.0 : 1e-3);
    try {
      const out = withInputBuffer(mod, pts1, (p1Ptr, p1Dt, p1Sh) =>
        withInputBuffer(mod, pts2, (p2Ptr, p2Dt, p2Sh) =>
          withOptionalInputBuffer(mod, K1, (k1Ptr, k1Dt, k1Sh, k1Arr) =>
            withOptionalInputBuffer(mod, K2, (k2Ptr, k2Dt, k2Sh, k2Arr) =>
              readOutputArrayList(
                mod,
                mod.calib3d_find_essential_matrix_5pt(
                  p1Ptr, p1Dt, p1Sh,
                  p2Ptr, p2Dt, p2Sh,
                  k1Ptr, k1Dt, k1Sh, k1Arr !== null,
                  k2Ptr, k2Dt, k2Sh, k2Arr !== null,
                  effThreshold, confidence, max_iterations, method, sampler, seed,
                  return_all_candidates,
                ),
              ),
            ),
          ),
        ),
      );
      return return_all_candidates ? out[0] : [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function find_fundamental_matrix_7pt(
    pts1: ArrayInput,
    pts2: ArrayInput,
    options: {
      threshold?: number;
      confidence?: number;
      max_iterations?: number;
      method?: string;
      sampler?: string;
      seed?: number;
      return_all_candidates?: boolean;
    } = {},
  ): NDArray | [NDArray, NDArray] {
    const {
      threshold = 1.0,
      confidence = 0.99,
      max_iterations = 2000,
      method = 'magsac++',
      sampler = 'prosac',
      seed = 42,
      return_all_candidates = false,
    } = options;
    try {
      const out = withInputBuffer(mod, pts1, (p1Ptr, p1Dt, p1Sh) =>
        withInputBuffer(mod, pts2, (p2Ptr, p2Dt, p2Sh) =>
          readOutputArrayList(
            mod,
            mod.calib3d_find_fundamental_matrix_7pt(
              p1Ptr, p1Dt, p1Sh,
              p2Ptr, p2Dt, p2Sh,
              threshold, confidence, max_iterations, method, sampler, seed,
              return_all_candidates,
            ),
          ),
        ),
      );
      return return_all_candidates ? out[0] : [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function recover_pose(
    E: ArrayInput,
    pts1: ArrayInput,
    pts2: ArrayInput,
    K1: ArrayInput | null = null,
    K2: ArrayInput | null = null,
    options: { mask?: ArrayInput | null; distance_thresh?: number } = {},
  ): [number, NDArray, NDArray, NDArray] {
    const { mask = null, distance_thresh = 50.0 } = options;
    try {
      const out = withInputBuffer(mod, E, (ePtr, eDt, eSh) =>
        withInputBuffer(mod, pts1, (p1Ptr, p1Dt, p1Sh) =>
          withInputBuffer(mod, pts2, (p2Ptr, p2Dt, p2Sh) =>
            withOptionalInputBuffer(mod, K1, (k1Ptr, k1Dt, k1Sh, k1Arr) =>
              withOptionalInputBuffer(mod, K2, (k2Ptr, k2Dt, k2Sh, k2Arr) =>
                withOptionalInputBuffer(mod, mask, (mPtr, mDt, mSh, mArr) =>
                  readOutputArrayList(
                    mod,
                    mod.calib3d_recover_pose(
                      ePtr, eDt, eSh,
                      p1Ptr, p1Dt, p1Sh,
                      p2Ptr, p2Dt, p2Sh,
                      k1Ptr, k1Dt, k1Sh, k1Arr !== null,
                      k2Ptr, k2Dt, k2Sh, k2Arr !== null,
                      mPtr, mDt, mSh, mArr !== null,
                      distance_thresh,
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      return [Number(out[0].data[0]), out[1], out[2], out[3]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function solve_pnp_p3p(
    object_points: ArrayInput,
    image_points: ArrayInput,
    K: ArrayInput,
    dist_coeffs: ArrayInput | null = null,
    options: {
      model?: 'pinhole' | 'fisheye';
      use_ransac?: boolean;
      threshold?: number;
      confidence?: number;
      max_iterations?: number;
      method?: string;
      sampler?: string;
      seed?: number;
      return_all_candidates?: boolean;
    } = {},
  ): [NDArray, NDArray] | [NDArray, NDArray, NDArray] {
    const {
      model = 'pinhole',
      use_ransac = true,
      threshold = 3.0,
      confidence = 0.99,
      max_iterations = 1000,
      method = 'magsac++',
      sampler = 'prosac',
      seed = 42,
      return_all_candidates = false,
    } = options;
    try {
      const out = withInputBuffer(mod, object_points, (oPtr, oDt, oSh) =>
        withInputBuffer(mod, image_points, (iPtr, iDt, iSh) =>
          withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
            withOptionalInputBuffer(mod, dist_coeffs, (dPtr, dDt, dSh, dArr) =>
              readOutputArrayList(
                mod,
                mod.calib3d_solve_pnp_p3p(
                  oPtr, oDt, oSh,
                  iPtr, iDt, iSh,
                  kPtr, kDt, kSh,
                  dPtr, dDt, dSh, dArr !== null,
                  model, use_ransac, threshold, confidence, max_iterations,
                  method, sampler, seed, return_all_candidates,
                ),
              ),
            ),
          ),
        ),
      );
      return return_all_candidates ? [out[0], out[1]] : [out[0], out[1], out[2]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function solve_pnp_sqpnp(
    object_points: ArrayInput,
    image_points: ArrayInput,
    K: ArrayInput,
    dist_coeffs: ArrayInput | null = null,
    options: { model?: 'pinhole' | 'fisheye'; weights?: ArrayInput | null } = {},
  ): [NDArray, NDArray] {
    const { model = 'pinhole', weights = null } = options;
    try {
      const out = withInputBuffer(mod, object_points, (oPtr, oDt, oSh) =>
        withInputBuffer(mod, image_points, (iPtr, iDt, iSh) =>
          withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
            withOptionalInputBuffer(mod, dist_coeffs, (dPtr, dDt, dSh, dArr) =>
              withOptionalInputBuffer(mod, weights, (wPtr, wDt, wSh, wArr) =>
                readOutputArrayList(
                  mod,
                  mod.calib3d_solve_pnp_sqpnp(
                    oPtr, oDt, oSh,
                    iPtr, iDt, iSh,
                    kPtr, kDt, kSh,
                    dPtr, dDt, dSh, dArr !== null,
                    wPtr, wDt, wSh, wArr !== null,
                    model,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function triangulate_points(
    P1: ArrayInput,
    P2: ArrayInput,
    pts1: ArrayInput,
    pts2: ArrayInput,
  ): NDArray {
    try {
      return withInputBuffer(mod, P1, (p1mPtr, p1mDt, p1mSh) =>
        withInputBuffer(mod, P2, (p2mPtr, p2mDt, p2mSh) =>
          withInputBuffer(mod, pts1, (pt1Ptr, pt1Dt, pt1Sh) =>
            withInputBuffer(mod, pts2, (pt2Ptr, pt2Dt, pt2Sh) =>
              readOutputArray(
                mod,
                mod.calib3d_triangulate_points(
                  p1mPtr, p1mDt, p1mSh,
                  p2mPtr, p2mDt, p2mSh,
                  pt1Ptr, pt1Dt, pt1Sh,
                  pt2Ptr, pt2Dt, pt2Sh,
                ),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function triangulate_points_nview(
    Ps: ArrayInput,
    points: ArrayInput,
    weights: ArrayInput | null = null,
  ): NDArray {
    try {
      return withInputBuffer(mod, Ps, (psPtr, psDt, psSh) =>
        withInputBuffer(mod, points, (ptPtr, ptDt, ptSh) =>
          withOptionalInputBuffer(mod, weights, (wPtr, wDt, wSh, wArr) =>
            readOutputArray(
              mod,
              mod.calib3d_triangulate_points_nview(
                psPtr, psDt, psSh,
                ptPtr, ptDt, ptSh,
                wPtr, wDt, wSh, wArr !== null,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function so3_exp(w: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, w, (ptr, dt, sh) =>
        readOutputArray(mod, mod.calib3d_so3_exp(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function so3_log(R: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, R, (ptr, dt, sh) =>
        readOutputArray(mod, mod.calib3d_so3_log(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function se3_exp(xi: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, xi, (ptr, dt, sh) =>
        readOutputArray(mod, mod.calib3d_se3_exp(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function se3_log(T: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, T, (ptr, dt, sh) =>
        readOutputArray(mod, mod.calib3d_se3_log(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function deleteWasmArrays(...arrs: any[]): void {
    for (const a of arrs) {
      try {
        a?.delete?.();
      } catch {
        // ignore cleanup errors
      }
    }
  }

  function stereo_rectify(
    K1: ArrayInput,
    dist1: ArrayInput | null,
    K2: ArrayInput,
    dist2: ArrayInput | null,
    image_size: [number, number] | readonly number[],
    R: ArrayInput,
    t: ArrayInput,
    flagsOrOpts: number | StereoRectifyOptions = {},
    alphaArg = -1.0,
  ): [NDArray, NDArray, NDArray, NDArray, NDArray] {
    let flags = 1024;
    let alpha = -1.0;
    if (isOptionsObject(flagsOrOpts)) {
      flags = flagsOrOpts.flags ?? 1024;
      alpha = flagsOrOpts.alpha ?? -1.0;
    } else {
      flags = flagsOrOpts;
      alpha = alphaArg;
    }
    if (!Array.isArray(image_size) || image_size.length !== 2) {
      throw new Error('image_size must be a 2-element [width, height] tuple');
    }
    const width = image_size[0] | 0;
    const height = image_size[1] | 0;
    if (width <= 0 || height <= 0) {
      throw new Error('image_size width and height must be positive');
    }
    try {
      const res = withInputBuffer(mod, K1, (k1Ptr, k1Dt, k1Sh) =>
        withOptionalInputBuffer(mod, dist1, (d1Ptr, d1Dt, d1Sh) =>
          withInputBuffer(mod, K2, (k2Ptr, k2Dt, k2Sh) =>
            withOptionalInputBuffer(mod, dist2, (d2Ptr, d2Dt, d2Sh) =>
              withInputBuffer(mod, R, (rPtr, rDt, rSh) =>
                withInputBuffer(mod, t, (tPtr, tDt, tSh) =>
                  mod.calib3d_stereo_rectify(
                    k1Ptr, k1Dt, k1Sh,
                    d1Ptr, d1Dt, d1Sh,
                    k2Ptr, k2Dt, k2Sh,
                    d2Ptr, d2Dt, d2Sh,
                    width, height,
                    rPtr, rDt, rSh,
                    tPtr, tDt, tSh,
                    flags | 0, alpha,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      if (!res.ok) {
        deleteWasmArrays(res.R1, res.R2, res.P1, res.P2, res.Q);
        throw new Error('stereo_rectify failed: invalid camera matrices, rotation, or baseline');
      }
      return [
        readOutputArray(mod, res.R1),
        readOutputArray(mod, res.R2),
        readOutputArray(mod, res.P1),
        readOutputArray(mod, res.P2),
        readOutputArray(mod, res.Q),
      ];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function stereo_rectify_uncalibrated(
    points1: ArrayInput,
    points2: ArrayInput,
    F: ArrayInput,
    image_size: [number, number] | readonly number[],
    thresholdOrOpts: number | { threshold?: number } = {},
  ): [boolean, NDArray, NDArray] {
    const threshold = isOptionsObject(thresholdOrOpts)
      ? (thresholdOrOpts.threshold ?? 5.0)
      : thresholdOrOpts;
    if (!Array.isArray(image_size) || image_size.length !== 2) {
      throw new Error('image_size must be a 2-element [width, height] tuple');
    }
    const width = image_size[0] | 0;
    const height = image_size[1] | 0;
    if (width <= 0 || height <= 0) {
      throw new Error('image_size width and height must be positive');
    }
    try {
      const res = withInputBuffer(mod, points1, (p1Ptr, p1Dt, p1Sh) =>
        withInputBuffer(mod, points2, (p2Ptr, p2Dt, p2Sh) =>
          withInputBuffer(mod, F, (fPtr, fDt, fSh) =>
            mod.calib3d_stereo_rectify_uncalibrated(
              p1Ptr, p1Dt, p1Sh,
              p2Ptr, p2Dt, p2Sh,
              fPtr, fDt, fSh,
              width, height, threshold,
            ),
          ),
        ),
      );
      return [
        Boolean(res.ok),
        readOutputArray(mod, res.H1),
        readOutputArray(mod, res.H2),
      ];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function stereo_bm(
    left: ArrayInput,
    right: ArrayInput,
    numDispOrOpts: number | StereoBmOptions = {},
    block_size = 11,
    min_disparity = 0,
    uniqueness_ratio = 15,
    speckle_window_size = 100,
    speckle_range = 2,
    prefilter_cap = 31,
  ): NDArray {
    let num_disparities = 64;
    if (isOptionsObject(numDispOrOpts)) {
      num_disparities = numDispOrOpts.num_disparities ?? 64;
      block_size = numDispOrOpts.block_size ?? 11;
      min_disparity = numDispOrOpts.min_disparity ?? 0;
      uniqueness_ratio = numDispOrOpts.uniqueness_ratio ?? 15;
      speckle_window_size = numDispOrOpts.speckle_window_size ?? 100;
      speckle_range = numDispOrOpts.speckle_range ?? 2;
      prefilter_cap = numDispOrOpts.prefilter_cap ?? 31;
    } else {
      num_disparities = numDispOrOpts;
    }
    if (num_disparities <= 0) {
      throw new Error('num_disparities must be positive');
    }
    if (block_size < 3 || (block_size % 2) === 0) {
      throw new Error('block_size must be an odd integer >= 3');
    }
    if (uniqueness_ratio < 0 || speckle_window_size < 0 || speckle_range < 0 || prefilter_cap < 0) {
      throw new Error('uniqueness_ratio, speckle parameters, and prefilter_cap must be non-negative');
    }
    try {
      return withInputBuffer(mod, left, (lPtr, lDt, lSh) =>
        withInputBuffer(mod, right, (rPtr, rDt, rSh) =>
          readOutputArray(
            mod,
            mod.calib3d_stereo_bm(
              lPtr, lDt, lSh,
              rPtr, rDt, rSh,
              num_disparities | 0, block_size | 0, min_disparity | 0,
              uniqueness_ratio | 0, speckle_window_size | 0, speckle_range | 0,
              prefilter_cap | 0,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function stereo_sgm(
    left: ArrayInput,
    right: ArrayInput,
    minDispOrOpts: number | StereoSgmOptions = {},
    num_disparities = 64,
    P1 = 10,
    P2 = 120,
    census_radius = 2,
    mode = 'sgm_8path',
    uniqueness_ratio = 10,
    disp12_max_diff = 1,
    speckle_window_size = 100,
    speckle_range = 2,
  ): NDArray {
    let min_disparity = 0;
    if (isOptionsObject(minDispOrOpts)) {
      min_disparity = minDispOrOpts.min_disparity ?? 0;
      num_disparities = minDispOrOpts.num_disparities ?? 64;
      P1 = minDispOrOpts.P1 ?? 10;
      P2 = minDispOrOpts.P2 ?? 120;
      census_radius = minDispOrOpts.census_radius ?? 2;
      mode = minDispOrOpts.mode ?? 'sgm_8path';
      uniqueness_ratio = minDispOrOpts.uniqueness_ratio ?? 10;
      disp12_max_diff = minDispOrOpts.disp12_max_diff ?? 1;
      speckle_window_size = minDispOrOpts.speckle_window_size ?? 100;
      speckle_range = minDispOrOpts.speckle_range ?? 2;
    } else {
      min_disparity = minDispOrOpts;
    }
    if (num_disparities <= 0) {
      throw new Error('num_disparities must be positive');
    }
    if (P1 < 0 || P2 < P1) {
      throw new Error('P1 must be non-negative and P2 >= P1');
    }
    if (census_radius < 1) {
      throw new Error('census_radius must be >= 1');
    }
    if (uniqueness_ratio < 0 || speckle_window_size < 0 || speckle_range < 0) {
      throw new Error('uniqueness_ratio and speckle parameters must be non-negative');
    }
    try {
      return withInputBuffer(mod, left, (lPtr, lDt, lSh) =>
        withInputBuffer(mod, right, (rPtr, rDt, rSh) =>
          readOutputArray(
            mod,
            mod.calib3d_stereo_sgm(
              lPtr, lDt, lSh,
              rPtr, rDt, rSh,
              min_disparity | 0, num_disparities | 0, P1 | 0, P2 | 0,
              census_radius | 0, mode, uniqueness_ratio | 0,
              disp12_max_diff | 0, speckle_window_size | 0, speckle_range | 0,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function filter_disparity_wls(
    disparity: ArrayInput,
    guide: ArrayInput,
    lambdaOrOpts: number | { lambda_reg?: number; sigma_color?: number; min_disparity?: number } = {},
    sigma_color = 1.5,
    min_disparity = 0,
  ): NDArray {
    let lambda_reg = 8000.0;
    if (isOptionsObject(lambdaOrOpts)) {
      lambda_reg = lambdaOrOpts.lambda_reg ?? 8000.0;
      sigma_color = lambdaOrOpts.sigma_color ?? sigma_color;
      min_disparity = lambdaOrOpts.min_disparity ?? min_disparity;
    } else {
      lambda_reg = lambdaOrOpts;
    }
    if (!Number.isFinite(lambda_reg) || lambda_reg < 0.0) {
      throw new Error('lambda_reg must be finite and non-negative');
    }
    if (!Number.isFinite(sigma_color) || sigma_color <= 0.0) {
      throw new Error('sigma_color must be finite and positive');
    }
    try {
      return withInputBuffer(mod, disparity, (dPtr, dDt, dSh) =>
        withInputBuffer(mod, guide, (gPtr, gDt, gSh) =>
          readOutputArray(
            mod,
            mod.calib3d_filter_disparity_wls(
              dPtr, dDt, dSh, gPtr, gDt, gSh, lambda_reg, sigma_color, min_disparity | 0,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function reproject_image_to_3d(
    disparity: ArrayInput,
    Q: ArrayInput,
    handleMissingOrOpts: boolean | { handle_missing_values?: boolean; min_disparity?: number } = {},
    min_disparity = 0,
  ): NDArray {
    let handle_missing_values: boolean;
    if (isOptionsObject(handleMissingOrOpts)) {
      handle_missing_values = Boolean(handleMissingOrOpts.handle_missing_values);
      min_disparity = handleMissingOrOpts.min_disparity ?? min_disparity;
    } else {
      handle_missing_values = Boolean(handleMissingOrOpts);
    }
    try {
      return withInputBuffer(mod, disparity, (dPtr, dDt, dSh) =>
        withInputBuffer(mod, Q, (qPtr, qDt, qSh) =>
          readOutputArray(
            mod,
            mod.calib3d_reproject_image_to_3d(
              dPtr, dDt, dSh, qPtr, qDt, qSh, handle_missing_values, min_disparity | 0,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function bundle_adjust(
    rvecs: ArrayInput,
    tvecs: ArrayInput,
    K: ArrayInput,
    dist_coeffs: ArrayInput | null,
    points_3d: ArrayInput,
    obs_cam_idx: ArrayInput,
    obs_pt_idx: ArrayInput,
    obs_uv: ArrayInput,
    options: BundleAdjustOptions = {},
  ): BundleAdjustResult {
    const {
      model = 'pinhole',
      fixed_cams = 1,
      optimize_intrinsics = false,
      optimize_distortion = false,
      loss = 'huber',
      f_scale = 1.0,
      max_iters = 50,
    } = options;
    if (!Number.isInteger(max_iters) || max_iters < 0) {
      throw new Error('max_iters must be a non-negative integer');
    }
    try {
      const res = withInputBuffer(mod, rvecs, (rvPtr, rvDt, rvSh) =>
        withInputBuffer(mod, tvecs, (tvPtr, tvDt, tvSh) =>
          withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
            withOptionalInputBuffer(mod, dist_coeffs, (dPtr, dDt, dSh) =>
              withInputBuffer(mod, points_3d, (pPtr, pDt, pSh) =>
                withInputBuffer(mod, obs_cam_idx, (ciPtr, ciDt, ciSh) =>
                  withInputBuffer(mod, obs_pt_idx, (piPtr, piDt, piSh) =>
                    withInputBuffer(mod, obs_uv, (uvPtr, uvDt, uvSh) =>
                      mod.calib3d_bundle_adjust(
                        rvPtr, rvDt, rvSh,
                        tvPtr, tvDt, tvSh,
                        kPtr, kDt, kSh,
                        dPtr, dDt, dSh,
                        pPtr, pDt, pSh,
                        ciPtr, ciDt, ciSh,
                        piPtr, piDt, piSh,
                        uvPtr, uvDt, uvSh,
                        model,
                        fixed_cams | 0,
                        Boolean(optimize_intrinsics),
                        Boolean(optimize_distortion),
                        loss,
                        f_scale,
                        max_iters | 0,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      try {
        return {
          rvecs: readOutputArray(mod, res.rvecs),
          tvecs: readOutputArray(mod, res.tvecs),
          K: readOutputArray(mod, res.K),
          dist_coeffs: readOutputArray(mod, res.dist_coeffs),
          points_3d: readOutputArray(mod, res.points_3d),
          initial_rmse: Number(res.initial_rmse),
          final_rmse: Number(res.final_rmse),
          iterations: Number(res.iterations),
          converged: Boolean(res.converged),
        };
      } catch (err) {
        deleteWasmArrays(res.rvecs, res.tvecs, res.K, res.dist_coeffs, res.points_3d);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function optimize_pose_graph(
    init_poses: ArrayInput,
    edges: ArrayInput,
    relative_poses: ArrayInput,
    options_or_info: ArrayInput | OptimizePoseGraphOptions | null = null,
    mode = 'se3',
    fixed_nodes: ArrayInput | null = null,
    loss = 'huber',
    f_scale = 1.0,
    max_iters = 50,
    tol = 1e-9,
  ): PoseGraphResult {
    let information: ArrayInput | null = null;
    if (isPlainOptionsObject(options_or_info)) {
      const opts = options_or_info as OptimizePoseGraphOptions;
      information = opts.information ?? null;
      mode = opts.mode ?? mode;
      fixed_nodes = opts.fixed_nodes ?? fixed_nodes;
      loss = opts.loss ?? loss;
      f_scale = opts.f_scale ?? f_scale;
      max_iters = opts.max_iters ?? max_iters;
      tol = opts.tol ?? tol;
    } else {
      information = options_or_info;
    }
    if (!Number.isInteger(max_iters) || max_iters < 0) {
      throw new Error('max_iters must be a non-negative integer');
    }
    try {
      const res = withInputBuffer(mod, init_poses, (initPtr, initDt, initSh) =>
        withInputBuffer(mod, edges, (edgesPtr, edgesDt, edgesSh) =>
          withInputBuffer(mod, relative_poses, (relPtr, relDt, relSh) =>
            withOptionalInputBuffer(mod, information, (infoPtr, infoDt, infoSh, infoArr) =>
              withOptionalInputBuffer(mod, fixed_nodes, (fixPtr, fixDt, fixSh, fixArr) =>
                mod.calib3d_optimize_pose_graph(
                  initPtr, initDt, initSh,
                  edgesPtr, edgesDt, edgesSh,
                  relPtr, relDt, relSh,
                  infoPtr, infoDt, infoSh, infoArr !== null,
                  mode,
                  fixPtr, fixDt, fixSh, fixArr !== null,
                  loss,
                  f_scale,
                  max_iters | 0,
                  tol,
                ),
              ),
            ),
          ),
        ),
      );
      try {
        return new PoseGraphResult({
          poses: readOutputArray(mod, res.poses),
          scales: readOutputArray(mod, res.scales),
          initial_cost: Number(res.initial_cost),
          final_cost: Number(res.final_cost),
          iterations: Number(res.iterations),
          converged: Boolean(res.converged),
        });
      } catch (err) {
        deleteWasmArrays(res.poses, res.scales);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function project_points_omni(
    points_3d: ArrayInput,
    rvec: ArrayInput,
    tvec: ArrayInput,
    K: ArrayInput,
    xi: number,
    dist_coeffs: ArrayInput | { dist_coeffs?: ArrayInput | null; return_jacobian?: boolean } | null = null,
    return_jacobian: boolean | { return_jacobian?: boolean } = false,
  ): NDArray | [NDArray, NDArray] {
    let resolvedDist: ArrayInput | null = null;
    let resolvedReturnJac = false;
    if (isPlainOptionsObject(dist_coeffs)) {
      const opts = dist_coeffs as { dist_coeffs?: ArrayInput | null; return_jacobian?: boolean };
      resolvedDist = opts.dist_coeffs ?? null;
      resolvedReturnJac = Boolean(opts.return_jacobian ?? false);
    } else {
      resolvedDist = dist_coeffs;
      resolvedReturnJac = isPlainOptionsObject(return_jacobian)
        ? Boolean((return_jacobian as { return_jacobian?: boolean }).return_jacobian ?? false)
        : Boolean(return_jacobian);
    }
    try {
      const out = withInputBuffer(mod, points_3d, (ptsPtr, ptsDt, ptsSh) =>
        withInputBuffer(mod, rvec, (rPtr, rDt, rSh) =>
          withInputBuffer(mod, tvec, (tPtr, tDt, tSh) =>
            withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
              withOptionalInputBuffer(mod, resolvedDist, (dPtr, dDt, dSh, dArr) =>
                readOutputArrayList(
                  mod,
                  mod.calib3d_project_points_omni(
                    ptsPtr, ptsDt, ptsSh,
                    rPtr, rDt, rSh,
                    tPtr, tDt, tSh,
                    kPtr, kDt, kSh,
                    xi,
                    dPtr, dDt, dSh, dArr !== null,
                    resolvedReturnJac,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      return resolvedReturnJac ? [out[0], out[1]] : out[0];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function undistort_points_omni(
    points_2d: ArrayInput,
    K: ArrayInput,
    xi: number,
    dist_coeffs: ArrayInput | { dist_coeffs?: ArrayInput | null; max_iters?: number; tol?: number } | null = null,
    max_iters = 20,
    tol = 1e-12,
  ): NDArray {
    let resolvedDist: ArrayInput | null = null;
    if (isPlainOptionsObject(dist_coeffs)) {
      const opts = dist_coeffs as { dist_coeffs?: ArrayInput | null; max_iters?: number; tol?: number };
      resolvedDist = opts.dist_coeffs ?? null;
      max_iters = opts.max_iters ?? max_iters;
      tol = opts.tol ?? tol;
    } else {
      resolvedDist = dist_coeffs;
    }
    try {
      return withInputBuffer(mod, points_2d, (ptsPtr, ptsDt, ptsSh) =>
        withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
          withOptionalInputBuffer(mod, resolvedDist, (dPtr, dDt, dSh, dArr) =>
            readOutputArray(
              mod,
              mod.calib3d_undistort_points_omni(
                ptsPtr, ptsDt, ptsSh,
                kPtr, kDt, kSh,
                xi,
                dPtr, dDt, dSh, dArr !== null,
                max_iters | 0,
                tol,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function calibrate_camera_omni(
    object_points_list: ArrayInput[],
    image_points_list: ArrayInput[],
    image_size: [number, number] | readonly number[],
    init_K: ArrayInput | { init_K?: ArrayInput | null; init_xi?: number; max_iters?: number } | null = null,
    init_xi = 1.0,
    max_iters = 100,
  ): CalibrateOmniResult {
    let resolvedInitK: ArrayInput | null = null;
    if (isPlainOptionsObject(init_K)) {
      const opts = init_K as { init_K?: ArrayInput | null; init_xi?: number; max_iters?: number };
      resolvedInitK = opts.init_K ?? null;
      init_xi = opts.init_xi ?? init_xi;
      max_iters = opts.max_iters ?? max_iters;
    } else {
      resolvedInitK = init_K;
    }
    if (!Array.isArray(object_points_list) || !Array.isArray(image_points_list) ||
        object_points_list.length !== image_points_list.length || object_points_list.length < 2) {
      throw new Error('Expected matching sequences of at least 2 views');
    }
    if (!Array.isArray(image_size) || image_size.length !== 2) {
      throw new Error('image_size must be a 2-element [width, height] tuple');
    }
    const imgW = image_size[0] | 0;
    const imgH = image_size[1] | 0;
    if (imgW <= 0 || imgH <= 0) {
      throw new Error('image_size width and height must be positive');
    }
    const counts = new Float64Array(object_points_list.length);
    const objChunks: Float64Array[] = [];
    const imgChunks: Float64Array[] = [];
    let totalPts = 0;
    for (let v = 0; v < object_points_list.length; ++v) {
      const ov = asNDArray(object_points_list[v]).astype('float64');
      const iv = asNDArray(image_points_list[v]).astype('float64');
      if (ov.ndim !== 2 || ov.shape[1] !== 3 || iv.ndim !== 2 || iv.shape[1] !== 2 || ov.shape[0] !== iv.shape[0]) {
        throw new Error('Each view must have matching (N, 3) object_points and (N, 2) image_points');
      }
      const n = ov.shape[0];
      counts[v] = n;
      totalPts += n;
      objChunks.push(ov.data as Float64Array);
      imgChunks.push(iv.data as Float64Array);
    }
    const objFlat = new Float64Array(totalPts * 3);
    const imgFlat = new Float64Array(totalPts * 2);
    let oOff = 0;
    let iOff = 0;
    for (let v = 0; v < objChunks.length; ++v) {
      objFlat.set(objChunks[v], oOff);
      imgFlat.set(imgChunks[v], iOff);
      oOff += objChunks[v].length;
      iOff += imgChunks[v].length;
    }
    const objNd = new NDArray(objFlat, [totalPts, 3], 'float64');
    const imgNd = new NDArray(imgFlat, [totalPts, 2], 'float64');

    try {
      const res = withInputBuffer(mod, objNd, (oPtr, oDt, oSh) =>
        withInputBuffer(mod, imgNd, (iPtr, iDt, iSh) =>
          withInputBuffer(mod, counts, (cPtr, cDt, cSh) =>
            withOptionalInputBuffer(mod, resolvedInitK, (kPtr, kDt, kSh, kArr) =>
              mod.calib3d_calibrate_camera_omni(
                oPtr, oDt, oSh,
                iPtr, iDt, iSh,
                cPtr, cDt, cSh,
                imgW, imgH,
                kPtr, kDt, kSh, kArr !== null,
                init_xi,
                max_iters | 0,
              ),
            ),
          ),
        ),
      );
      try {
        return {
          K: readOutputArray(mod, res.K),
          xi: Number(res.xi),
          dist_coeffs: readOutputArray(mod, res.dist_coeffs),
          rvecs: readOutputArray(mod, res.rvecs),
          tvecs: readOutputArray(mod, res.tvecs),
          rmse: Number(res.rmse),
          converged: Boolean(res.converged),
        };
      } catch (err) {
        deleteWasmArrays(res.K, res.dist_coeffs, res.rvecs, res.tvecs);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function calibrate_hand_eye(
    R_gripper2base: ArrayInput,
    t_gripper2base: ArrayInput,
    R_target2cam: ArrayInput,
    t_target2cam: ArrayInput,
    method: 'tsai' | 'daniilidis' | string | { method?: 'tsai' | 'daniilidis' | string } = 'tsai',
  ): [NDArray, NDArray] {
    const resolvedMethod = isPlainOptionsObject(method)
      ? (method.method ?? 'tsai')
      : method;
    try {
      const res = withInputBuffer(mod, R_gripper2base, (rgPtr, rgDt, rgSh) =>
        withInputBuffer(mod, t_gripper2base, (tgPtr, tgDt, tgSh) =>
          withInputBuffer(mod, R_target2cam, (rcPtr, rcDt, rcSh) =>
            withInputBuffer(mod, t_target2cam, (tcPtr, tcDt, tcSh) =>
              mod.calib3d_calibrate_hand_eye(
                rgPtr, rgDt, rgSh,
                tgPtr, tgDt, tgSh,
                rcPtr, rcDt, rcSh,
                tcPtr, tcDt, tcSh,
                resolvedMethod,
              ),
            ),
          ),
        ),
      );
      try {
        return [readOutputArray(mod, res.R), readOutputArray(mod, res.t)];
      } catch (err) {
        deleteWasmArrays(res.R, res.t);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function detect_charuco_corners(
    image: ArrayInput,
    marker_corners: ArrayInput,
    marker_ids: ArrayInput,
    squares_x: number,
    squares_y: number,
    square_length: number,
    marker_length: number,
    subpix_win: number | { subpix_win?: number } = 3,
  ): [NDArray, NDArray] {
    const resolvedSubpix = isPlainOptionsObject(subpix_win)
      ? (subpix_win.subpix_win ?? 3)
      : subpix_win;
    try {
      const res = withInputBuffer(mod, image, (imgPtr, imgDt, imgSh) =>
        withInputBuffer(mod, marker_corners, (mcPtr, mcDt, mcSh) =>
          withInputBuffer(mod, marker_ids, (midPtr, midDt, midSh) =>
            mod.calib3d_detect_charuco_corners(
              imgPtr, imgDt, imgSh,
              mcPtr, mcDt, mcSh,
              midPtr, midDt, midSh,
              squares_x | 0,
              squares_y | 0,
              square_length,
              marker_length,
              resolvedSubpix | 0,
            ),
          ),
        ),
      );
      try {
        return [readOutputArray(mod, res.corners), readOutputArray(mod, res.ids)];
      } catch (err) {
        deleteWasmArrays(res.corners, res.ids);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function estimate_pose_charuco_board(
    charuco_corners: ArrayInput,
    charuco_ids: ArrayInput,
    squares_x: number,
    squares_y: number,
    square_length: number,
    marker_length: number,
    K: ArrayInput,
    dist_coeffs: ArrayInput | null = null,
  ): [boolean, NDArray, NDArray, NDArray] {
    try {
      const res = withInputBuffer(mod, charuco_corners, (ccPtr, ccDt, ccSh) =>
        withInputBuffer(mod, charuco_ids, (cidPtr, cidDt, cidSh) =>
          withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
            withOptionalInputBuffer(mod, dist_coeffs, (dPtr, dDt, dSh, dArr) =>
              mod.calib3d_estimate_pose_charuco_board(
                ccPtr, ccDt, ccSh,
                cidPtr, cidDt, cidSh,
                squares_x | 0,
                squares_y | 0,
                square_length,
                marker_length,
                kPtr, kDt, kSh,
                dPtr, dDt, dSh,
                dArr !== null,
              ),
            ),
          ),
        ),
      );
      try {
        return [
          Boolean(res.success),
          readOutputArray(mod, res.rvec),
          readOutputArray(mod, res.tvec),
          readOutputArray(mod, res.inliers),
        ];
      } catch (err) {
        deleteWasmArrays(res.rvec, res.tvec, res.inliers);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function project_points_fisheye(
    object_points: ArrayInput,
    rvec: ArrayInput,
    tvec: ArrayInput,
    K: ArrayInput,
    D: ArrayInput | { D?: ArrayInput | null } | null = null,
  ): NDArray {
    const resolvedD = isPlainOptionsObject(D) ? ((D as { D?: ArrayInput | null }).D ?? null) : D;
    try {
      return withInputBuffer(mod, object_points, (ptsPtr, ptsDt, ptsSh) =>
        withInputBuffer(mod, rvec, (rPtr, rDt, rSh) =>
          withInputBuffer(mod, tvec, (tPtr, tDt, tSh) =>
            withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
              withOptionalInputBuffer(mod, resolvedD, (dPtr, dDt, dSh, dArr) =>
                readOutputArray(
                  mod,
                  wasm.calib3d_project_points_fisheye(
                    ptsPtr, ptsDt, ptsSh,
                    rPtr, rDt, rSh,
                    tPtr, tDt, tSh,
                    kPtr, kDt, kSh,
                    dPtr, dDt, dSh, dArr !== null,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function undistort_points_fisheye(
    distorted: ArrayInput,
    K: ArrayInput,
    DOrOpts: ArrayInput | UndistortPointsFisheyeOptions | null = null,
    ROrOpts: ArrayInput | Omit<UndistortPointsFisheyeOptions, 'D'> | null = null,
    POrOpts: ArrayInput | { P?: ArrayInput | null; max_iters?: number } | null = null,
    max_iters = 15,
  ): NDArray {
    let resolvedD: ArrayInput | null = null;
    let resolvedR: ArrayInput | null = null;
    let resolvedP: ArrayInput | null = null;
    if (isPlainOptionsObject(DOrOpts)) {
      const opts = DOrOpts as UndistortPointsFisheyeOptions;
      resolvedD = opts.D ?? null;
      resolvedR = opts.R ?? null;
      resolvedP = opts.P ?? null;
      max_iters = opts.max_iters ?? max_iters;
    } else {
      resolvedD = DOrOpts;
      if (isPlainOptionsObject(ROrOpts)) {
        const opts = ROrOpts as Omit<UndistortPointsFisheyeOptions, 'D'>;
        resolvedR = opts.R ?? null;
        resolvedP = opts.P ?? null;
        max_iters = opts.max_iters ?? max_iters;
      } else {
        resolvedR = ROrOpts;
        if (isPlainOptionsObject(POrOpts)) {
          const opts = POrOpts as { P?: ArrayInput | null; max_iters?: number };
          resolvedP = opts.P ?? null;
          max_iters = opts.max_iters ?? max_iters;
        } else {
          resolvedP = POrOpts;
        }
      }
    }
    try {
      return withInputBuffer(mod, distorted, (ptsPtr, ptsDt, ptsSh) =>
        withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
          withOptionalInputBuffer(mod, resolvedD, (dPtr, dDt, dSh, dArr) =>
            withOptionalInputBuffer(mod, resolvedR, (rPtr, rDt, rSh, rArr) =>
              withOptionalInputBuffer(mod, resolvedP, (pPtr, pDt, pSh, pArr) =>
                readOutputArray(
                  mod,
                  wasm.calib3d_undistort_points_fisheye(
                    ptsPtr, ptsDt, ptsSh,
                    kPtr, kDt, kSh,
                    dPtr, dDt, dSh, dArr !== null,
                    rPtr, rDt, rSh, rArr !== null,
                    pPtr, pDt, pSh, pArr !== null,
                    max_iters | 0,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function calibrate_camera_fisheye(
    object_points_list: ArrayInput[],
    image_points_list: ArrayInput[],
    image_size: [number, number] | readonly number[],
    DOrOpts: ArrayInput | CalibrateCameraFisheyeOptions | null = null,
    flags = 0,
  ): CalibrateResult {
    let resolvedD: ArrayInput | null = null;
    if (isPlainOptionsObject(DOrOpts)) {
      const opts = DOrOpts as CalibrateCameraFisheyeOptions;
      resolvedD = opts.D ?? null;
      flags = opts.flags ?? flags;
    } else {
      resolvedD = DOrOpts;
    }
    if (!Array.isArray(object_points_list) || !Array.isArray(image_points_list) ||
        object_points_list.length !== image_points_list.length || object_points_list.length < 2) {
      throw new Error('Expected matching sequences of at least 2 views');
    }
    if (!Array.isArray(image_size) || image_size.length !== 2) {
      throw new Error('image_size must be a 2-element [width, height] tuple');
    }
    const imgW = image_size[0] | 0;
    const imgH = image_size[1] | 0;
    if (imgW <= 0 || imgH <= 0) {
      throw new Error('image_size width and height must be positive');
    }
    const counts = new Float64Array(object_points_list.length);
    const objChunks: Float64Array[] = [];
    const imgChunks: Float64Array[] = [];
    let totalPts = 0;
    for (let v = 0; v < object_points_list.length; ++v) {
      const ov = asNDArray(object_points_list[v]).astype('float64');
      const iv = asNDArray(image_points_list[v]).astype('float64');
      if (ov.ndim !== 2 || ov.shape[1] !== 3 || iv.ndim !== 2 || iv.shape[1] !== 2 || ov.shape[0] !== iv.shape[0]) {
        throw new Error('Each view must have matching (N, 3) object_points and (N, 2) image_points');
      }
      const n = ov.shape[0];
      counts[v] = n;
      totalPts += n;
      objChunks.push(ov.data as Float64Array);
      imgChunks.push(iv.data as Float64Array);
    }
    const objFlat = new Float64Array(totalPts * 3);
    const imgFlat = new Float64Array(totalPts * 2);
    let oOff = 0;
    let iOff = 0;
    for (let v = 0; v < objChunks.length; ++v) {
      objFlat.set(objChunks[v], oOff);
      imgFlat.set(imgChunks[v], iOff);
      oOff += objChunks[v].length;
      iOff += imgChunks[v].length;
    }
    const objNd = new NDArray(objFlat, [totalPts, 3], 'float64');
    const imgNd = new NDArray(imgFlat, [totalPts, 2], 'float64');

    try {
      const res = withInputBuffer(mod, objNd, (oPtr, oDt, oSh) =>
        withInputBuffer(mod, imgNd, (iPtr, iDt, iSh) =>
          withInputBuffer(mod, counts, (cPtr, cDt, cSh) =>
            withOptionalInputBuffer(mod, resolvedD, (dPtr, dDt, dSh, dArr) =>
              wasm.calib3d_calibrate_camera_fisheye(
                oPtr, oDt, oSh,
                iPtr, iDt, iSh,
                cPtr, cDt, cSh,
                imgW, imgH,
                dPtr, dDt, dSh, dArr !== null,
                flags | 0,
              ),
            ),
          ),
        ),
      );
      try {
        return new CalibrateResult({
          rms: Number(res.rms),
          camera_matrix: readOutputArray(mod, res.camera_matrix),
          dist_coeffs: readOutputArray(mod, res.dist_coeffs),
          rvecs: readOutputArray(mod, res.rvecs),
          tvecs: readOutputArray(mod, res.tvecs),
          converged: Boolean(res.converged),
        });
      } catch (err) {
        deleteWasmArrays(res.camera_matrix, res.dist_coeffs, res.rvecs, res.tvecs);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function calibrate_stereo(
    object_points_list: ArrayInput[],
    image_points_1: ArrayInput[],
    image_points_2: ArrayInput[],
    K1: ArrayInput,
    D1: ArrayInput | null,
    K2: ArrayInput,
    D2: ArrayInput | null,
    image_size: [number, number] | readonly number[],
    fixIntrinsicsOrOpts: boolean | CalibrateStereoOptions = true,
  ): [number, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray] {
    const fix_intrinsics = isPlainOptionsObject(fixIntrinsicsOrOpts)
      ? Boolean(fixIntrinsicsOrOpts.fix_intrinsics ?? true)
      : Boolean(fixIntrinsicsOrOpts);
    if (!Array.isArray(object_points_list) || !Array.isArray(image_points_1) || !Array.isArray(image_points_2) ||
        object_points_list.length !== image_points_1.length ||
        object_points_list.length !== image_points_2.length ||
        object_points_list.length < 1) {
      throw new Error('Expected matching sequences of at least 1 view');
    }
    if (!Array.isArray(image_size) || image_size.length !== 2) {
      throw new Error('image_size must be a 2-element [width, height] tuple');
    }
    const imgW = image_size[0] | 0;
    const imgH = image_size[1] | 0;
    if (imgW <= 0 || imgH <= 0) {
      throw new Error('image_size width and height must be positive');
    }
    const nViews = object_points_list.length;
    const counts = new Float64Array(nViews);
    const objChunks: Float64Array[] = [];
    const i1Chunks: Float64Array[] = [];
    const i2Chunks: Float64Array[] = [];
    let totalPts = 0;
    for (let v = 0; v < nViews; ++v) {
      const ov = asNDArray(object_points_list[v]).astype('float64');
      const p1 = asNDArray(image_points_1[v]).astype('float64');
      const p2 = asNDArray(image_points_2[v]).astype('float64');
      if (ov.ndim !== 2 || ov.shape[1] !== 3 ||
          p1.ndim !== 2 || p1.shape[1] !== 2 ||
          p2.ndim !== 2 || p2.shape[1] !== 2 ||
          ov.shape[0] !== p1.shape[0] || ov.shape[0] !== p2.shape[0]) {
        throw new Error('Each view must have matching (N, 3) object_points and (N, 2) image_points');
      }
      const n = ov.shape[0];
      counts[v] = n;
      totalPts += n;
      objChunks.push(ov.data as Float64Array);
      i1Chunks.push(p1.data as Float64Array);
      i2Chunks.push(p2.data as Float64Array);
    }
    const objFlat = new Float64Array(totalPts * 3);
    const i1Flat = new Float64Array(totalPts * 2);
    const i2Flat = new Float64Array(totalPts * 2);
    let oOff = 0;
    let pOff = 0;
    for (let v = 0; v < nViews; ++v) {
      objFlat.set(objChunks[v], oOff);
      i1Flat.set(i1Chunks[v], pOff);
      i2Flat.set(i2Chunks[v], pOff);
      oOff += objChunks[v].length;
      pOff += i1Chunks[v].length;
    }
    const objNd = new NDArray(objFlat, [totalPts, 3], 'float64');
    const i1Nd = new NDArray(i1Flat, [totalPts, 2], 'float64');
    const i2Nd = new NDArray(i2Flat, [totalPts, 2], 'float64');

    try {
      const res = withInputBuffer(mod, objNd, (oPtr, oDt, oSh) =>
        withInputBuffer(mod, i1Nd, (i1Ptr, i1Dt, i1Sh) =>
          withInputBuffer(mod, i2Nd, (i2Ptr, i2Dt, i2Sh) =>
            withInputBuffer(mod, counts, (cPtr, cDt, cSh) =>
              withInputBuffer(mod, K1, (k1Ptr, k1Dt, k1Sh) =>
                withOptionalInputBuffer(mod, D1, (d1Ptr, d1Dt, d1Sh, d1Arr) =>
                  withInputBuffer(mod, K2, (k2Ptr, k2Dt, k2Sh) =>
                    withOptionalInputBuffer(mod, D2, (d2Ptr, d2Dt, d2Sh, d2Arr) =>
                      wasm.calib3d_calibrate_stereo(
                        oPtr, oDt, oSh,
                        i1Ptr, i1Dt, i1Sh,
                        i2Ptr, i2Dt, i2Sh,
                        cPtr, cDt, cSh,
                        k1Ptr, k1Dt, k1Sh,
                        d1Ptr, d1Dt, d1Sh, d1Arr !== null,
                        k2Ptr, k2Dt, k2Sh,
                        d2Ptr, d2Dt, d2Sh, d2Arr !== null,
                        imgW, imgH,
                        fix_intrinsics,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      try {
        return [
          Number(res.rms),
          readOutputArray(mod, res.K1),
          readOutputArray(mod, res.D1),
          readOutputArray(mod, res.K2),
          readOutputArray(mod, res.D2),
          readOutputArray(mod, res.R),
          readOutputArray(mod, res.T),
          readOutputArray(mod, res.E),
          readOutputArray(mod, res.F),
        ];
      } catch (err) {
        deleteWasmArrays(res.K1, res.D1, res.K2, res.D2, res.R, res.T, res.E, res.F);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function reconstruct_sfm(
    K: ArrayInput,
    keypoints_list: ArrayInput[],
    pairwise_matches: PairwiseMatchEntry[],
    maxReprojOrOpts: number | ReconstructSfmOptions = 4.0,
    min_inliers = 12,
    ba_iters = 30,
  ): SfmResult {
    let max_reproj_err = 4.0;
    if (isPlainOptionsObject(maxReprojOrOpts)) {
      max_reproj_err = maxReprojOrOpts.max_reproj_err ?? 4.0;
      min_inliers = maxReprojOrOpts.min_inliers ?? min_inliers;
      ba_iters = maxReprojOrOpts.ba_iters ?? ba_iters;
    } else {
      max_reproj_err = maxReprojOrOpts;
    }
    if (!Array.isArray(keypoints_list)) {
      throw new Error('keypoints_list must be a sequence of (N_v, 2) arrays');
    }
    if (!Array.isArray(pairwise_matches)) {
      throw new Error('pairwise_matches must be a sequence of [view_i, view_j, matches] entries');
    }
    if (!Number.isInteger(ba_iters) || ba_iters < 0) {
      throw new Error('ba_iters must be a non-negative integer');
    }

    const nViews = keypoints_list.length;
    const kpCounts = new Float64Array(nViews);
    const kpChunks: Float64Array[] = [];
    let totalKp = 0;
    for (let v = 0; v < nViews; ++v) {
      const kv = asNDArray(keypoints_list[v]).astype('float64');
      if (kv.size === 0 && (kv.ndim === 1 || (kv.ndim === 2 && kv.shape[1] === 2))) {
        kpCounts[v] = 0;
        continue;
      }
      if (kv.ndim !== 2 || kv.shape[1] !== 2) {
        throw new Error(`keypoints_list[${v}] must have shape (N, 2)`);
      }
      const n = kv.shape[0];
      kpCounts[v] = n;
      totalKp += n;
      kpChunks.push(kv.data as Float64Array);
    }
    const kpFlat = new Float64Array(totalKp * 2);
    let kpOff = 0;
    for (let i = 0; i < kpChunks.length; ++i) {
      kpFlat.set(kpChunks[i], kpOff);
      kpOff += kpChunks[i].length;
    }
    const kpNd = new NDArray(kpFlat, [totalKp, 2], 'float64');

    const nPairs = pairwise_matches.length;
    const pairViews = new Float64Array(nPairs * 2);
    const matchCounts = new Float64Array(nPairs);
    const matchChunks: Float64Array[] = [];
    let totalMatches = 0;
    for (let p = 0; p < nPairs; ++p) {
      const entry = pairwise_matches[p];
      let vi: number;
      let vj: number;
      let rawMatches: ArrayInput;
      if (Array.isArray(entry)) {
        if (entry.length !== 3) {
          throw new Error('Each pairwise_matches entry must be a 3-tuple [view_i, view_j, matches]');
        }
        vi = Number(entry[0]);
        vj = Number(entry[1]);
        rawMatches = entry[2];
      } else if (isPlainOptionsObject(entry) && 'view_i' in entry && 'view_j' in entry && 'matches' in entry) {
        vi = Number(entry.view_i);
        vj = Number(entry.view_j);
        rawMatches = entry.matches;
      } else {
        throw new Error('Each pairwise_matches entry must be [view_i, view_j, matches] or { view_i, view_j, matches }');
      }
      if (!Number.isInteger(vi) || !Number.isInteger(vj) || vi < 0 || vj < 0 || vi >= nViews || vj >= nViews) {
        throw new Error('pairwise_matches view index out of bounds');
      }
      pairViews[2 * p + 0] = vi;
      pairViews[2 * p + 1] = vj;

      const mv = asNDArray(rawMatches).astype('float64');
      if (mv.size === 0 && (mv.ndim === 1 || (mv.ndim === 2 && mv.shape[1] === 2))) {
        matchCounts[p] = 0;
        continue;
      }
      if (mv.ndim !== 2 || mv.shape[1] !== 2) {
        throw new Error('pairwise matches array must have shape (P, 2)');
      }
      const mc = mv.shape[0];
      matchCounts[p] = mc;
      totalMatches += mc;
      matchChunks.push(mv.data as Float64Array);
    }
    const matchFlat = new Float64Array(totalMatches * 2);
    let mOff = 0;
    for (let i = 0; i < matchChunks.length; ++i) {
      matchFlat.set(matchChunks[i], mOff);
      mOff += matchChunks[i].length;
    }
    const pairViewsNd = new NDArray(pairViews, [nPairs, 2], 'float64');
    const matchesNd = new NDArray(matchFlat, [totalMatches, 2], 'float64');

    try {
      const res = withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
        withInputBuffer(mod, kpNd, (kpPtr, kpDt, kpSh) =>
          withInputBuffer(mod, kpCounts, (kcPtr, kcDt, kcSh) =>
            withInputBuffer(mod, pairViewsNd, (pvPtr, pvDt, pvSh) =>
              withInputBuffer(mod, matchesNd, (mPtr, mDt, mSh) =>
                withInputBuffer(mod, matchCounts, (mcPtr, mcDt, mcSh) =>
                  wasm.calib3d_reconstruct_sfm(
                    kPtr, kDt, kSh,
                    kpPtr, kpDt, kpSh,
                    kcPtr, kcDt, kcSh,
                    pvPtr, pvDt, pvSh,
                    mPtr, mDt, mSh,
                    mcPtr, mcDt, mcSh,
                    max_reproj_err,
                    min_inliers | 0,
                    ba_iters | 0,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      try {
        return new SfmResult({
          poses: readOutputArray(mod, res.poses),
          points3d: readOutputArray(mod, res.points3d),
          camera_indices: readOutputArray(mod, res.camera_indices),
          point_indices: readOutputArray(mod, res.point_indices),
          registered_views: readOutputArray(mod, res.registered_views),
          reproj_rmse: Number(res.reproj_rmse),
        });
      } catch (err) {
        deleteWasmArrays(res.poses, res.points3d, res.camera_indices, res.point_indices, res.registered_views);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function direct_align_se3(
    rgb0: ArrayInput,
    depth0: ArrayInput,
    rgb1: ArrayInput,
    depth1: ArrayInput,
    K: ArrayInput,
    initTOrOpts: ArrayInput | DirectAlignSe3Options | null = null,
    max_iters = 20,
    min_depth = 0.05,
    max_depth = 10.0,
  ): [NDArray, number, number] {
    let init_T: ArrayInput | null = null;
    if (isPlainOptionsObject(initTOrOpts)) {
      const opts = initTOrOpts as DirectAlignSe3Options;
      init_T = opts.init_T ?? null;
      max_iters = opts.max_iters ?? max_iters;
      min_depth = opts.min_depth ?? min_depth;
      max_depth = opts.max_depth ?? max_depth;
    } else {
      init_T = initTOrOpts;
    }
    if (!Number.isInteger(max_iters) || max_iters < 0) {
      throw new Error('max_iters must be a non-negative integer');
    }
    try {
      const res = withInputBuffer(mod, rgb0, (r0Ptr, r0Dt, r0Sh) =>
        withInputBuffer(mod, depth0, (d0Ptr, d0Dt, d0Sh) =>
          withInputBuffer(mod, rgb1, (r1Ptr, r1Dt, r1Sh) =>
            withInputBuffer(mod, depth1, (d1Ptr, d1Dt, d1Sh) =>
              withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
                withOptionalInputBuffer(mod, init_T, (iPtr, iDt, iSh, iArr) =>
                  wasm.calib3d_direct_align_se3(
                    r0Ptr, r0Dt, r0Sh,
                    d0Ptr, d0Dt, d0Sh,
                    r1Ptr, r1Dt, r1Sh,
                    d1Ptr, d1Dt, d1Sh,
                    kPtr, kDt, kSh,
                    iPtr, iDt, iSh, iArr !== null,
                    max_iters | 0,
                    min_depth,
                    max_depth,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      try {
        return [
          readOutputArray(mod, res.T_01),
          Number(res.rmse),
          Number(res.valid_pixels),
        ];
      } catch (err) {
        deleteWasmArrays(res.T_01);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function stereo_patchmatch(
    left: ArrayInput,
    right: ArrayInput,
    maxDispOrOpts: number | StereoPatchMatchOptions = {},
    patch_radius = 7,
    iterations = 3,
    gamma = 10.0,
    alpha = 0.9,
    tau_col = 10.0,
    tau_grad = 2.0,
  ): [NDArray, NDArray] {
    let max_disparity = 64;
    if (isPlainOptionsObject(maxDispOrOpts)) {
      max_disparity = maxDispOrOpts.max_disparity ?? 64;
      patch_radius = maxDispOrOpts.patch_radius ?? 7;
      iterations = maxDispOrOpts.iterations ?? 3;
      gamma = maxDispOrOpts.gamma ?? 10.0;
      alpha = maxDispOrOpts.alpha ?? 0.9;
      tau_col = maxDispOrOpts.tau_col ?? 10.0;
      tau_grad = maxDispOrOpts.tau_grad ?? 2.0;
    } else {
      max_disparity = maxDispOrOpts;
    }
    try {
      const res = withInputBuffer(mod, left, (lPtr, lDt, lSh) =>
        withInputBuffer(mod, right, (rPtr, rDt, rSh) =>
          wasm.calib3d_stereo_patchmatch(
            lPtr, lDt, lSh,
            rPtr, rDt, rSh,
            max_disparity | 0,
            patch_radius | 0,
            iterations | 0,
            gamma,
            alpha,
            tau_col,
            tau_grad,
          ),
        ),
      );
      try {
        return [
          readOutputArray(mod, res.disparity),
          readOutputArray(mod, res.normals),
        ];
      } catch (err) {
        deleteWasmArrays(res.disparity, res.normals);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    bundle_adjust,
    PoseGraphResult,
    optimize_pose_graph,
    project_points_omni,
    undistort_points_omni,
    calibrate_camera_omni,
    calibrate_hand_eye,
    detect_charuco_corners,
    estimate_pose_charuco_board,
    project_points,
    project_points_fisheye,
    undistort_points,
    undistort_points_fisheye,
    init_undistort_rectify_map,
    undistort_image,
    calibrate_camera,
    calibrate_camera_fisheye,
    calibrate_stereo,
    find_essential_matrix_5pt,
    find_fundamental_matrix_7pt,
    recover_pose,
    solve_pnp_p3p,
    solve_pnp_sqpnp,
    triangulate_points,
    triangulate_points_nview,
    so3_exp,
    so3_log,
    se3_exp,
    se3_log,
    CalibrateResult,
    ImuPreintegrator: BoundImuPreintegrator,
    SfmResult,
    reconstruct_sfm,
    direct_align_se3,
    stereo_rectify,
    stereo_rectify_uncalibrated,
    stereo_bm,
    stereo_sgm,
    stereo_patchmatch,
    filter_disparity_wls,
    reproject_image_to_3d,
    // COORDINATOR_STEREO_TS_HOOK
  };
}

export type Calib3dModule = ReturnType<typeof createCalib3dModule>;
