import { isOptionsObject } from '../helpers.js';
import {
  HeapNDArray,
  NDArray,
  NDArrayInput,
  allocTypedArray,
  asNDArray,
  readOutputArray,
  translateWasmError,
  withOptionalInputBuffer,
  withWasmInput,
} from '../ndarray.js';
import { BorderMode, DTypeName, SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArrayInput;
export type BBoxTuple = [number, number, number, number];
export type BBoxInput = ArrayInput | { x: number; y: number; w: number; h: number };

export interface TrackerKcfOptions {
  feature?: 'hog' | 'raw' | 'gray' | string;
  interp_factor?: number;
  sigma?: number;
  lam?: number;
}

export interface TrackerCsrtOptions {
  num_hog_bins?: number;
  padding?: number;
}

export interface MeanShiftOptions {
  max_iters?: number;
  eps?: number;
}

export interface CamShiftOptions {
  max_iters?: number;
  eps?: number;
}

export type CamShiftResult = [[[number, number], [number, number], number], BBoxTuple];

export type CameraMotionModel = 'translation' | 'rigid' | 'affine' | 'homography' | string;
export type TrajectorySmoothMode = 'gaussian' | 'box' | string;

export interface MultiObjectTrackerOptions {
  max_age?: number;
  min_hits?: number;
  iou_threshold?: number;
  high_thresh?: number;
  low_thresh?: number;
  appearance_weight?: number;
  gate_mahalanobis?: number;
}

export interface MultiObjectTrackerUpdateOptions {
  scores?: ArrayInput | null;
  embeddings?: ArrayInput | null;
  class_ids?: ArrayInput | null;
}

export interface EstimateCameraTrajectoryOptions {
  motion_model?: CameraMotionModel;
  max_corners?: number;
  ransac_thresh?: number;
}

export interface SmoothCameraTrajectoryOptions {
  radius?: number;
  mode?: TrajectorySmoothMode;
  sigma?: number;
}

export interface StabilizeFrameSequenceOptions {
  radius?: number;
  motion_model?: CameraMotionModel;
  border_mode?: BorderMode | string;
  crop_ratio?: number;
}

export interface WarpFlowOptions {
  border_mode?: BorderMode | string;
  cval?: number;
}

export interface InterpolateFrameFlowOptions {
  flow01?: ArrayInput | null;
  flow10?: ArrayInput | null;
  t?: number;
}

function isPlainOptions(v: unknown): v is Record<string, any> {
  return isOptionsObject(v) && !(v instanceof HeapNDArray);
}

interface HandleState {
  mod: SlimCVWasmModule;
  handle: any;
  disposed: boolean;
}

const handleStates = new WeakMap<object, HandleState>();
let activeMod: SlimCVWasmModule | null = null;

function takeActiveMod(): SlimCVWasmModule {
  if (!activeMod) {
    throw new Error('Tracking classes must be instantiated via the initialized SlimCV tracking module');
  }
  return activeMod;
}

function getAliveState(obj: object, name: string): HandleState {
  const st = handleStates.get(obj);
  if (!st || st.disposed || !st.handle) {
    throw new Error(`${name} has been disposed`);
  }
  return st;
}

function disposeState(obj: object): void {
  const st = handleStates.get(obj);
  if (st && !st.disposed && st.handle) {
    st.handle.delete();
    st.handle = null;
    st.disposed = true;
  }
}

function toFlatF64(input: ArrayInput, expectedLen: number, name: string): number[] {
  const arr = asNDArray(input);
  if (arr.size !== expectedLen) {
    throw new RangeError(`${name} expected ${expectedLen} elements, got ${arr.size}`);
  }
  const out = new Array<number>(expectedLen);
  const src = arr.data as ArrayLike<number>;
  for (let i = 0; i < expectedLen; ++i) {
    out[i] = Number(src[i]);
  }
  return out;
}

function parseBBox(bbox: BBoxInput, name: string): BBoxTuple {
  let vals: number[];
  if (isOptionsObject(bbox) && 'x' in bbox && 'y' in bbox && 'w' in bbox && 'h' in bbox) {
    vals = [Number(bbox.x), Number(bbox.y), Number(bbox.w), Number(bbox.h)];
  } else {
    vals = toFlatF64(bbox as ArrayInput, 4, name);
  }
  for (let i = 0; i < 4; ++i) {
    if (!Number.isFinite(vals[i])) {
      throw new RangeError(`${name} entries must be finite`);
    }
  }
  return [vals[0], vals[1], vals[2], vals[3]];
}

export class KalmanFilter {
  constructor(dim_x: number, dim_z: number) {
    const mod = takeActiveMod();
    try {
      const handle = new mod.TrackingKalmanFilter(dim_x, dim_z);
      handleStates.set(this, { mod, handle, disposed: false });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get dim_x(): number {
    return getAliveState(this, 'KalmanFilter').handle.dimX();
  }

  get dim_z(): number {
    return getAliveState(this, 'KalmanFilter').handle.dimZ();
  }

  get x(): NDArray {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    return readOutputArray(mod, handle.getX());
  }

  set x(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setX(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get P(): NDArray {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    return readOutputArray(mod, handle.getP());
  }

  set P(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setP(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get F(): NDArray {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    return readOutputArray(mod, handle.getF());
  }

  set F(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setF(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get H(): NDArray {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    return readOutputArray(mod, handle.getH());
  }

  set H(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setH(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get Q(): NDArray {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    return readOutputArray(mod, handle.getQ());
  }

  set Q(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setQ(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get R(): NDArray {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    return readOutputArray(mod, handle.getR());
  }

  set R(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setR(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  predict(F: ArrayInput | null = null, Q: ArrayInput | null = null): NDArray {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    try {
      return withOptionalInputBuffer(mod, F, (fPtr, fDt, fSh) =>
        withOptionalInputBuffer(mod, Q, (qPtr, qDt, qSh) =>
          readOutputArray(mod, handle.predict(fPtr, fDt, fSh, qPtr, qDt, qSh)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  update(z: ArrayInput, H: ArrayInput | null = null, R: ArrayInput | null = null): NDArray {
    const { mod, handle } = getAliveState(this, 'KalmanFilter');
    try {
      return withWasmInput(mod, z, (zPtr, zDt, zSh) =>
        withOptionalInputBuffer(mod, H, (hPtr, hDt, hSh) =>
          withOptionalInputBuffer(mod, R, (rPtr, rDt, rSh) =>
            readOutputArray(mod, handle.update(zPtr, zDt, zSh, hPtr, hDt, hSh, rPtr, rDt, rSh)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  dispose(): void {
    disposeState(this);
  }
}

export class ExtendedKalmanFilter {
  constructor(dim_x: number, dim_z: number) {
    const mod = takeActiveMod();
    try {
      const handle = new mod.TrackingExtendedKalmanFilter(dim_x, dim_z);
      handleStates.set(this, { mod, handle, disposed: false });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get dim_x(): number {
    return getAliveState(this, 'ExtendedKalmanFilter').handle.dimX();
  }

  get dim_z(): number {
    return getAliveState(this, 'ExtendedKalmanFilter').handle.dimZ();
  }

  get x(): NDArray {
    const { mod, handle } = getAliveState(this, 'ExtendedKalmanFilter');
    return readOutputArray(mod, handle.getX());
  }

  set x(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'ExtendedKalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setX(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get P(): NDArray {
    const { mod, handle } = getAliveState(this, 'ExtendedKalmanFilter');
    return readOutputArray(mod, handle.getP());
  }

  set P(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'ExtendedKalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setP(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get Q(): NDArray {
    const { mod, handle } = getAliveState(this, 'ExtendedKalmanFilter');
    return readOutputArray(mod, handle.getQ());
  }

  set Q(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'ExtendedKalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setQ(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get R(): NDArray {
    const { mod, handle } = getAliveState(this, 'ExtendedKalmanFilter');
    return readOutputArray(mod, handle.getR());
  }

  set R(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'ExtendedKalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setR(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  predict(
    x_next: ArrayInput | ((x: NDArray) => ArrayInput | [ArrayInput, ArrayInput]),
    F: ArrayInput | ((x: NDArray) => ArrayInput) | null = null,
    Q: ArrayInput | null = null,
  ): NDArray {
    const { mod, handle } = getAliveState(this, 'ExtendedKalmanFilter');
    let xVal: ArrayInput;
    let fVal: ArrayInput | null = typeof F === 'function' ? null : F;
    const xCur = typeof x_next === 'function' || typeof F === 'function' ? this.x : null;

    if (typeof x_next === 'function') {
      const res = x_next(xCur!);
      if (F === null && Array.isArray(res) && res.length === 2 && typeof res[0] !== 'number') {
        xVal = res[0] as ArrayInput;
        fVal = res[1] as ArrayInput;
      } else {
        xVal = res as ArrayInput;
      }
    } else {
      xVal = x_next;
    }

    if (typeof F === 'function') {
      fVal = F(xCur!);
    }
    if (fVal === null || fVal === undefined) {
      throw new Error('F must be provided to ExtendedKalmanFilter.predict');
    }

    try {
      return withWasmInput(mod, xVal, (xPtr, xDt, xSh) =>
        withWasmInput(mod, fVal!, (fPtr, fDt, fSh) =>
          withOptionalInputBuffer(mod, Q, (qPtr, qDt, qSh) =>
            readOutputArray(mod, handle.predict(xPtr, xDt, xSh, fPtr, fDt, fSh, qPtr, qDt, qSh)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  update(
    z: ArrayInput,
    h_z: ArrayInput | ((x: NDArray) => ArrayInput | [ArrayInput, ArrayInput]),
    H: ArrayInput | ((x: NDArray) => ArrayInput) | null = null,
    R: ArrayInput | null = null,
  ): NDArray {
    const { mod, handle } = getAliveState(this, 'ExtendedKalmanFilter');
    let hVal: ArrayInput;
    let HVal: ArrayInput | null = typeof H === 'function' ? null : H;
    const xCur = typeof h_z === 'function' || typeof H === 'function' ? this.x : null;

    if (typeof h_z === 'function') {
      const res = h_z(xCur!);
      if (H === null && Array.isArray(res) && res.length === 2 && typeof res[0] !== 'number') {
        hVal = res[0] as ArrayInput;
        HVal = res[1] as ArrayInput;
      } else {
        hVal = res as ArrayInput;
      }
    } else {
      hVal = h_z;
    }

    if (typeof H === 'function') {
      HVal = H(xCur!);
    }
    if (HVal === null || HVal === undefined) {
      throw new Error('H must be provided to ExtendedKalmanFilter.update');
    }

    try {
      return withWasmInput(mod, z, (zPtr, zDt, zSh) =>
        withWasmInput(mod, hVal, (hzPtr, hzDt, hzSh) =>
          withWasmInput(mod, HVal!, (hPtr, hDt, hSh) =>
            withOptionalInputBuffer(mod, R, (rPtr, rDt, rSh) =>
              readOutputArray(
                mod,
                handle.update(zPtr, zDt, zSh, hzPtr, hzDt, hzSh, hPtr, hDt, hSh, rPtr, rDt, rSh),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  dispose(): void {
    disposeState(this);
  }
}

export class UnscentedKalmanFilter {
  constructor(dim_x: number, dim_z: number, alpha = 1e-3, beta = 2.0, kappa = 0.0) {
    const mod = takeActiveMod();
    try {
      const handle = new mod.TrackingUnscentedKalmanFilter(dim_x, dim_z, alpha, beta, kappa);
      handleStates.set(this, { mod, handle, disposed: false });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get dim_x(): number {
    return getAliveState(this, 'UnscentedKalmanFilter').handle.dimX();
  }

  get dim_z(): number {
    return getAliveState(this, 'UnscentedKalmanFilter').handle.dimZ();
  }

  get alpha(): number {
    return getAliveState(this, 'UnscentedKalmanFilter').handle.alpha();
  }

  get beta(): number {
    return getAliveState(this, 'UnscentedKalmanFilter').handle.beta();
  }

  get kappa(): number {
    return getAliveState(this, 'UnscentedKalmanFilter').handle.kappa();
  }

  get Wm(): NDArray {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    return readOutputArray(mod, handle.getWm());
  }

  get Wc(): NDArray {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    return readOutputArray(mod, handle.getWc());
  }

  get x(): NDArray {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    return readOutputArray(mod, handle.getX());
  }

  set x(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setX(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get P(): NDArray {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    return readOutputArray(mod, handle.getP());
  }

  set P(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setP(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get Q(): NDArray {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    return readOutputArray(mod, handle.getQ());
  }

  set Q(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setQ(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get R(): NDArray {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    return readOutputArray(mod, handle.getR());
  }

  set R(value: ArrayInput) {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    try {
      withWasmInput(mod, value, (ptr, dt, sh) => handle.setR(ptr, dt, sh));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  sigma_points(): NDArray {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    try {
      return readOutputArray(mod, handle.sigmaPoints());
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  predict_from_sigma_points(sigmas_f: ArrayInput, Q: ArrayInput | null = null): NDArray {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    try {
      return withWasmInput(mod, sigmas_f, (sfPtr, sfDt, sfSh) =>
        withOptionalInputBuffer(mod, Q, (qPtr, qDt, qSh) =>
          readOutputArray(mod, handle.predictFromSigmaPoints(sfPtr, sfDt, sfSh, qPtr, qDt, qSh)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  update_from_sigma_points(
    z: ArrayInput,
    sigmas_h: ArrayInput,
    R: ArrayInput | null = null,
    sigmas_x: ArrayInput | null = null,
  ): NDArray {
    const { mod, handle } = getAliveState(this, 'UnscentedKalmanFilter');
    try {
      return withWasmInput(mod, z, (zPtr, zDt, zSh) =>
        withWasmInput(mod, sigmas_h, (shPtr, shDt, shSh) =>
          withOptionalInputBuffer(mod, R, (rPtr, rDt, rSh) =>
            withOptionalInputBuffer(mod, sigmas_x, (sxPtr, sxDt, sxSh) =>
              readOutputArray(
                mod,
                handle.updateFromSigmaPoints(
                  zPtr, zDt, zSh, shPtr, shDt, shSh, rPtr, rDt, rSh, sxPtr, sxDt, sxSh,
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

  predict(fx: (x: NDArray) => ArrayInput, Q: ArrayInput | null = null): NDArray {
    const sigmas = this.sigma_points();
    const ns = sigmas.shape[0];
    const nx = sigmas.shape[1];
    const src = sigmas.data as Float64Array;
    const out = new Float64Array(ns * nx);
    for (let i = 0; i < ns; ++i) {
      const sVec = new NDArray(src.subarray(i * nx, (i + 1) * nx).slice(), [nx], 'float64');
      const mapped = toFlatF64(fx(sVec), nx, 'fx(sigma)');
      out.set(mapped, i * nx);
    }
    return this.predict_from_sigma_points(new NDArray(out, [ns, nx], 'float64'), Q);
  }

  update(z: ArrayInput, hx: (x: NDArray) => ArrayInput, R: ArrayInput | null = null): NDArray {
    const nz = this.dim_z;
    const sigmas = this.sigma_points();
    const ns = sigmas.shape[0];
    const nx = sigmas.shape[1];
    const src = sigmas.data as Float64Array;
    const out = new Float64Array(ns * nz);
    for (let i = 0; i < ns; ++i) {
      const sVec = new NDArray(src.subarray(i * nx, (i + 1) * nx).slice(), [nx], 'float64');
      const mapped = toFlatF64(hx(sVec), nz, 'hx(sigma)');
      out.set(mapped, i * nz);
    }
    return this.update_from_sigma_points(z, new NDArray(out, [ns, nz], 'float64'), R, sigmas);
  }

  dispose(): void {
    disposeState(this);
  }
}

export class BackgroundSubtractorMOG2 {
  constructor(history = 500, var_threshold = 16.0, detect_shadows = true) {
    const mod = takeActiveMod();
    try {
      const handle = new mod.TrackingBackgroundSubtractorMOG2(history, var_threshold, detect_shadows);
      handleStates.set(this, { mod, handle, disposed: false });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get history(): number {
    return getAliveState(this, 'BackgroundSubtractorMOG2').handle.history();
  }

  get var_threshold(): number {
    return getAliveState(this, 'BackgroundSubtractorMOG2').handle.varThreshold();
  }

  get detect_shadows(): boolean {
    return getAliveState(this, 'BackgroundSubtractorMOG2').handle.detectShadows();
  }

  apply(image: ArrayInput, learning_rate = -1.0): NDArray {
    const { mod, handle } = getAliveState(this, 'BackgroundSubtractorMOG2');
    try {
      return withWasmInput(mod, image, (ptr, dt, sh) =>
        readOutputArray(mod, handle.apply(ptr, dt, sh, learning_rate)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get_background_image(): NDArray {
    const { mod, handle } = getAliveState(this, 'BackgroundSubtractorMOG2');
    try {
      return readOutputArray(mod, handle.getBackgroundImage());
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  dispose(): void {
    disposeState(this);
  }
}

export class BackgroundSubtractorKNN {
  constructor(
    history = 500,
    dist2_threshold = 400.0,
    detect_shadows = true,
    n_samples = 20,
    knn_samples = 2,
  ) {
    const mod = takeActiveMod();
    try {
      const handle = new mod.TrackingBackgroundSubtractorKNN(
        history,
        dist2_threshold,
        detect_shadows,
        n_samples,
        knn_samples,
      );
      handleStates.set(this, { mod, handle, disposed: false });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get history(): number {
    return getAliveState(this, 'BackgroundSubtractorKNN').handle.history();
  }

  get dist2_threshold(): number {
    return getAliveState(this, 'BackgroundSubtractorKNN').handle.dist2Threshold();
  }

  get detect_shadows(): boolean {
    return getAliveState(this, 'BackgroundSubtractorKNN').handle.detectShadows();
  }

  get n_samples(): number {
    return getAliveState(this, 'BackgroundSubtractorKNN').handle.nSamples();
  }

  get knn_samples(): number {
    return getAliveState(this, 'BackgroundSubtractorKNN').handle.knnSamples();
  }

  apply(image: ArrayInput, learning_rate = -1.0): NDArray {
    const { mod, handle } = getAliveState(this, 'BackgroundSubtractorKNN');
    try {
      return withWasmInput(mod, image, (ptr, dt, sh) =>
        readOutputArray(mod, handle.apply(ptr, dt, sh, learning_rate)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get_background_image(): NDArray {
    const { mod, handle } = getAliveState(this, 'BackgroundSubtractorKNN');
    try {
      return readOutputArray(mod, handle.getBackgroundImage());
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  dispose(): void {
    disposeState(this);
  }
}

class CorrelationTrackerBase {
  readonly #trackerName: string;

  protected constructor(trackerName: string, createHandle: (mod: SlimCVWasmModule) => any) {
    this.#trackerName = trackerName;
    const mod = takeActiveMod();
    try {
      const handle = createHandle(mod);
      handleStates.set(this, { mod, handle, disposed: false });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get initialized(): boolean {
    return Boolean(getAliveState(this, this.#trackerName).handle.initialized());
  }

  init(image: ArrayInput, bbox: BBoxInput): boolean {
    const { mod, handle } = getAliveState(this, this.#trackerName);
    const [x, y, w, h] = parseBBox(bbox, 'bbox');
    try {
      return withWasmInput(mod, image, (ptr, dt, sh) =>
        Boolean(handle.init(ptr, dt, sh, x, y, w, h)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  update(image: ArrayInput): [boolean, BBoxTuple] {
    const { mod, handle } = getAliveState(this, this.#trackerName);
    try {
      const res = withWasmInput(mod, image, (ptr, dt, sh) =>
        handle.update(ptr, dt, sh),
      );
      return [Boolean(res.ok), [res.x, res.y, res.w, res.h]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  dispose(): void {
    disposeState(this);
  }

  delete(): void {
    disposeState(this);
  }
}

export class TrackerMOSSE extends CorrelationTrackerBase {
  constructor() {
    super('TrackerMOSSE', (mod) => new mod.WasmTrackerMOSSE());
  }
}

export class TrackerKCF extends CorrelationTrackerBase {
  constructor(
    featureOrOpts: 'hog' | 'raw' | 'gray' | string | TrackerKcfOptions = 'hog',
    interp_factor = 0.012,
    sigma = 0.6,
    lam = 1e-4,
  ) {
    let feature = 'hog';
    let interpFactorVal = interp_factor;
    let sigmaVal = sigma;
    let lamVal = lam;
    if (isOptionsObject(featureOrOpts)) {
      feature = featureOrOpts.feature ?? 'hog';
      interpFactorVal = featureOrOpts.interp_factor ?? interp_factor;
      sigmaVal = featureOrOpts.sigma ?? sigma;
      lamVal = featureOrOpts.lam ?? lam;
    } else {
      feature = featureOrOpts;
    }
    super('TrackerKCF', (mod) =>
      new mod.WasmTrackerKCF(feature, Number(interpFactorVal), Number(sigmaVal), Number(lamVal)),
    );
  }
}

export class TrackerCSRT extends CorrelationTrackerBase {
  constructor(
    numHogBinsOrOpts: number | TrackerCsrtOptions = 9,
    padding = 3.0,
  ) {
    let num_hog_bins = 9;
    let paddingVal = padding;
    if (isOptionsObject(numHogBinsOrOpts)) {
      num_hog_bins = numHogBinsOrOpts.num_hog_bins ?? 9;
      paddingVal = numHogBinsOrOpts.padding ?? padding;
    } else {
      num_hog_bins = numHogBinsOrOpts;
    }
    super('TrackerCSRT', (mod) =>
      new mod.WasmTrackerCSRT(Math.trunc(num_hog_bins), Number(paddingVal)),
    );
  }
}

export class MultiObjectTracker {
  constructor(
    maxAgeOrOpts: number | MultiObjectTrackerOptions = 30,
    min_hits = 3,
    iou_threshold = 0.3,
    high_thresh = 0.5,
    low_thresh = 0.1,
    appearance_weight = 0.0,
    gate_mahalanobis = 9.488,
  ) {
    let maxAgeVal = 30;
    let minHitsVal = min_hits;
    let iouThreshVal = iou_threshold;
    let highThreshVal = high_thresh;
    let lowThreshVal = low_thresh;
    let appearanceWeightVal = appearance_weight;
    let gateMahalanobisVal = gate_mahalanobis;
    if (isOptionsObject(maxAgeOrOpts)) {
      maxAgeVal = maxAgeOrOpts.max_age ?? 30;
      minHitsVal = maxAgeOrOpts.min_hits ?? min_hits;
      iouThreshVal = maxAgeOrOpts.iou_threshold ?? iou_threshold;
      highThreshVal = maxAgeOrOpts.high_thresh ?? high_thresh;
      lowThreshVal = maxAgeOrOpts.low_thresh ?? low_thresh;
      appearanceWeightVal = maxAgeOrOpts.appearance_weight ?? appearance_weight;
      gateMahalanobisVal = maxAgeOrOpts.gate_mahalanobis ?? gate_mahalanobis;
    } else {
      maxAgeVal = maxAgeOrOpts;
    }

    const mod = takeActiveMod();
    try {
      const handle = new mod.TrackingMultiObjectTracker(
        Math.trunc(maxAgeVal),
        Math.trunc(minHitsVal),
        Number(iouThreshVal),
        Number(highThreshVal),
        Number(lowThreshVal),
        Number(appearanceWeightVal),
        Number(gateMahalanobisVal),
      );
      handleStates.set(this, { mod, handle, disposed: false });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  get frame_count(): number {
    return getAliveState(this, 'MultiObjectTracker').handle.frameCount();
  }

  get next_id(): number {
    return getAliveState(this, 'MultiObjectTracker').handle.nextId();
  }

  get max_age(): number {
    return getAliveState(this, 'MultiObjectTracker').handle.maxAge();
  }

  get min_hits(): number {
    return getAliveState(this, 'MultiObjectTracker').handle.minHits();
  }

  update(
    detections: ArrayInput,
    scoresOrOpts: ArrayInput | null | MultiObjectTrackerUpdateOptions = null,
    embeddings: ArrayInput | null = null,
    class_ids: ArrayInput | null = null,
  ): NDArray {
    const { mod, handle } = getAliveState(this, 'MultiObjectTracker');
    let scoresVal: ArrayInput | null = null;
    let embeddingsVal: ArrayInput | null = embeddings;
    let classIdsVal: ArrayInput | null = class_ids;
    if (isPlainOptions(scoresOrOpts)) {
      const opts = scoresOrOpts as MultiObjectTrackerUpdateOptions;
      scoresVal = opts.scores ?? null;
      embeddingsVal = opts.embeddings ?? embeddings;
      classIdsVal = opts.class_ids ?? class_ids;
    } else {
      scoresVal = scoresOrOpts;
    }

    try {
      return withWasmInput(mod, detections, (dPtr, dDt, dSh) =>
        withOptionalInputBuffer(mod, scoresVal, (sPtr, sDt, sSh, sArr) =>
          withOptionalInputBuffer(mod, embeddingsVal, (ePtr, eDt, eSh, eArr) =>
            withOptionalInputBuffer(mod, classIdsVal, (cPtr, cDt, cSh, cArr) =>
              readOutputArray(
                mod,
                handle.update(
                  dPtr, dDt, dSh,
                  sArr !== null, sPtr, sDt, sSh,
                  eArr !== null, ePtr, eDt, eSh,
                  cArr !== null, cPtr, cDt, cSh,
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

  active_tracks(): NDArray {
    const { mod, handle } = getAliveState(this, 'MultiObjectTracker');
    try {
      return readOutputArray(mod, handle.activeTracks());
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  reset(): void {
    const { mod, handle } = getAliveState(this, 'MultiObjectTracker');
    try {
      handle.reset();
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  destroy(): void {
    disposeState(this);
  }

  dispose(): void {
    disposeState(this);
  }
}

export interface TrackingModule {
  KalmanFilter: new (dim_x: number, dim_z: number) => KalmanFilter;
  ExtendedKalmanFilter: new (dim_x: number, dim_z: number) => ExtendedKalmanFilter;
  UnscentedKalmanFilter: new (
    dim_x: number,
    dim_z: number,
    alpha?: number,
    beta?: number,
    kappa?: number,
  ) => UnscentedKalmanFilter;
  BackgroundSubtractorMOG2: new (
    history?: number,
    var_threshold?: number,
    detect_shadows?: boolean,
  ) => BackgroundSubtractorMOG2;
  BackgroundSubtractorKNN: new (
    history?: number,
    dist2_threshold?: number,
    detect_shadows?: boolean,
    n_samples?: number,
    knn_samples?: number,
  ) => BackgroundSubtractorKNN;
  TrackerMOSSE: new () => TrackerMOSSE;
  TrackerKCF: new (
    featureOrOpts?: 'hog' | 'raw' | 'gray' | string | TrackerKcfOptions,
    interp_factor?: number,
    sigma?: number,
    lam?: number,
  ) => TrackerKCF;
  TrackerCSRT: new (
    numHogBinsOrOpts?: number | TrackerCsrtOptions,
    padding?: number,
  ) => TrackerCSRT;
  MultiObjectTracker: new (
    maxAgeOrOpts?: number | MultiObjectTrackerOptions,
    min_hits?: number,
    iou_threshold?: number,
    high_thresh?: number,
    low_thresh?: number,
    appearance_weight?: number,
    gate_mahalanobis?: number,
  ) => MultiObjectTracker;
  mean_shift_track: (
    prob_image: ArrayInput,
    window: BBoxInput,
    maxItersOrOpts?: number | MeanShiftOptions,
    eps?: number,
  ) => [BBoxTuple, number];
  camshift: (
    prob_image: ArrayInput,
    window: BBoxInput,
    maxItersOrOpts?: number | CamShiftOptions,
    eps?: number,
  ) => CamShiftResult;
  estimate_camera_trajectory: (
    frames: ArrayInput | readonly ArrayInput[],
    motionModelOrOpts?: CameraMotionModel | EstimateCameraTrajectoryOptions,
    max_corners?: number,
    ransac_thresh?: number,
  ) => NDArray;
  smooth_camera_trajectory: (
    transforms: ArrayInput,
    radiusOrOpts?: number | SmoothCameraTrajectoryOptions,
    mode?: TrajectorySmoothMode,
    sigma?: number,
  ) => NDArray;
  stabilize_frame_sequence: (
    frames: ArrayInput | readonly ArrayInput[],
    radiusOrOpts?: number | StabilizeFrameSequenceOptions,
    motion_model?: CameraMotionModel,
    border_mode?: BorderMode | string,
    crop_ratio?: number,
  ) => NDArray;
  warp_flow: (
    image: ArrayInput,
    flow: ArrayInput,
    borderModeOrOpts?: BorderMode | string | WarpFlowOptions,
    cval?: number,
  ) => NDArray;
  interpolate_frame_flow: (
    frame0: ArrayInput,
    frame1: ArrayInput,
    flow01OrOpts?: ArrayInput | null | InterpolateFrameFlowOptions,
    flow10?: ArrayInput | null,
    t?: number,
  ) => NDArray;
}

export function createTrackingModule(mod: SlimCVWasmModule): TrackingModule {
  class BoundKalmanFilter extends KalmanFilter {
    constructor(dim_x: number, dim_z: number) {
      const prev = activeMod;
      activeMod = mod;
      try {
        super(dim_x, dim_z);
      } finally {
        activeMod = prev;
      }
    }
  }

  class BoundExtendedKalmanFilter extends ExtendedKalmanFilter {
    constructor(dim_x: number, dim_z: number) {
      const prev = activeMod;
      activeMod = mod;
      try {
        super(dim_x, dim_z);
      } finally {
        activeMod = prev;
      }
    }
  }

  class BoundUnscentedKalmanFilter extends UnscentedKalmanFilter {
    constructor(dim_x: number, dim_z: number, alpha = 1e-3, beta = 2.0, kappa = 0.0) {
      const prev = activeMod;
      activeMod = mod;
      try {
        super(dim_x, dim_z, alpha, beta, kappa);
      } finally {
        activeMod = prev;
      }
    }
  }

  class BoundBackgroundSubtractorMOG2 extends BackgroundSubtractorMOG2 {
    constructor(history = 500, var_threshold = 16.0, detect_shadows = true) {
      const prev = activeMod;
      activeMod = mod;
      try {
        super(history, var_threshold, detect_shadows);
      } finally {
        activeMod = prev;
      }
    }
  }

  class BoundBackgroundSubtractorKNN extends BackgroundSubtractorKNN {
    constructor(
      history = 500,
      dist2_threshold = 400.0,
      detect_shadows = true,
      n_samples = 20,
      knn_samples = 2,
    ) {
      const prev = activeMod;
      activeMod = mod;
      try {
        super(history, dist2_threshold, detect_shadows, n_samples, knn_samples);
      } finally {
        activeMod = prev;
      }
    }
  }

  class BoundTrackerMOSSE extends TrackerMOSSE {
    constructor() {
      const prev = activeMod;
      activeMod = mod;
      try {
        super();
      } finally {
        activeMod = prev;
      }
    }
  }

  class BoundTrackerKCF extends TrackerKCF {
    constructor(
      featureOrOpts: 'hog' | 'raw' | 'gray' | string | TrackerKcfOptions = 'hog',
      interp_factor = 0.012,
      sigma = 0.6,
      lam = 1e-4,
    ) {
      const prev = activeMod;
      activeMod = mod;
      try {
        super(featureOrOpts, interp_factor, sigma, lam);
      } finally {
        activeMod = prev;
      }
    }
  }

  class BoundTrackerCSRT extends TrackerCSRT {
    constructor(
      numHogBinsOrOpts: number | TrackerCsrtOptions = 9,
      padding = 3.0,
    ) {
      const prev = activeMod;
      activeMod = mod;
      try {
        super(numHogBinsOrOpts, padding);
      } finally {
        activeMod = prev;
      }
    }
  }

  class BoundMultiObjectTracker extends MultiObjectTracker {
    constructor(
      maxAgeOrOpts: number | MultiObjectTrackerOptions = 30,
      min_hits = 3,
      iou_threshold = 0.3,
      high_thresh = 0.5,
      low_thresh = 0.1,
      appearance_weight = 0.0,
      gate_mahalanobis = 9.488,
    ) {
      const prev = activeMod;
      activeMod = mod;
      try {
        super(
          maxAgeOrOpts,
          min_hits,
          iou_threshold,
          high_thresh,
          low_thresh,
          appearance_weight,
          gate_mahalanobis,
        );
      } finally {
        activeMod = prev;
      }
    }
  }

  function stackFramesInput(
    frames: ArrayInput | readonly ArrayInput[],
    fnName: string,
  ): NDArray | HeapNDArray {
    if (!Array.isArray(frames)) {
      const single = frames as ArrayInput;
      return single instanceof HeapNDArray ? single : asNDArray(single);
    }
    if (frames.length === 0) {
      throw new RangeError(`${fnName} requires at least one frame`);
    }
    const firstItem = frames[0];
    if (
      !(firstItem instanceof NDArray) &&
      !(firstItem instanceof HeapNDArray) &&
      !ArrayBuffer.isView(firstItem)
    ) {
      return asNDArray(frames as ArrayInput);
    }
    const frameArrs = frames.map((item) => asNDArray(item));
    const first = frameArrs[0];
    if (first.ndim !== 2 && first.ndim !== 3) {
      throw new RangeError(`${fnName} frame items must be 2D (H, W) or 3D (H, W, C)`);
    }
    let allSameDtype = true;
    for (let i = 1; i < frameArrs.length; ++i) {
      const f = frameArrs[i];
      if (f.ndim !== first.ndim || f.shape.some((d, ax) => d !== first.shape[ax])) {
        throw new RangeError(`${fnName} frames must all have identical shapes`);
      }
      if (f.dtype !== first.dtype) {
        allSameDtype = false;
      }
    }
    const targetDType: DTypeName =
      allSameDtype && (first.dtype === 'uint8' || first.dtype === 'float32' || first.dtype === 'float64')
        ? first.dtype
        : 'float64';
    const frameElems = first.size;
    const stackedBuf = allocTypedArray(targetDType, frameArrs.length * frameElems);
    for (let i = 0; i < frameArrs.length; ++i) {
      const converted = frameArrs[i].dtype === targetDType ? frameArrs[i] : frameArrs[i].astype(targetDType);
      (stackedBuf as any).set(converted.data as any, i * frameElems);
    }
    return new NDArray(stackedBuf, [frameArrs.length, ...first.shape], targetDType);
  }

  function estimate_camera_trajectory(
    frames: ArrayInput | readonly ArrayInput[],
    motionModelOrOpts: CameraMotionModel | EstimateCameraTrajectoryOptions = 'affine',
    max_corners = 300,
    ransac_thresh = 3.0,
  ): NDArray {
    let motion_model: CameraMotionModel = 'affine';
    let maxCornersVal = max_corners;
    let ransacThreshVal = ransac_thresh;
    if (isOptionsObject(motionModelOrOpts)) {
      motion_model = motionModelOrOpts.motion_model ?? 'affine';
      maxCornersVal = motionModelOrOpts.max_corners ?? max_corners;
      ransacThreshVal = motionModelOrOpts.ransac_thresh ?? ransac_thresh;
    } else {
      motion_model = motionModelOrOpts;
    }
    const stacked = stackFramesInput(frames, 'estimate_camera_trajectory');
    try {
      return withWasmInput(mod, stacked, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.tracking_estimate_camera_trajectory(
            ptr,
            dt,
            sh,
            motion_model,
            Math.trunc(maxCornersVal),
            Number(ransacThreshVal),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function smooth_camera_trajectory(
    transforms: ArrayInput,
    radiusOrOpts: number | SmoothCameraTrajectoryOptions = 15,
    mode: TrajectorySmoothMode = 'gaussian',
    sigma = 0.0,
  ): NDArray {
    let radiusVal = 15;
    let modeVal = mode;
    let sigmaVal = sigma;
    if (isOptionsObject(radiusOrOpts)) {
      radiusVal = radiusOrOpts.radius ?? 15;
      modeVal = radiusOrOpts.mode ?? mode;
      sigmaVal = radiusOrOpts.sigma ?? sigma;
    } else {
      radiusVal = radiusOrOpts;
    }
    try {
      return withWasmInput(mod, transforms, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.tracking_smooth_camera_trajectory(
            ptr,
            dt,
            sh,
            Math.trunc(radiusVal),
            modeVal,
            Number(sigmaVal),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function stabilize_frame_sequence(
    frames: ArrayInput | readonly ArrayInput[],
    radiusOrOpts: number | StabilizeFrameSequenceOptions = 15,
    motion_model: CameraMotionModel = 'affine',
    border_mode: BorderMode | string = 'reflect',
    crop_ratio = 0.0,
  ): NDArray {
    let radiusVal = 15;
    let motionModelVal = motion_model;
    let borderModeVal = border_mode;
    let cropRatioVal = crop_ratio;
    if (isOptionsObject(radiusOrOpts)) {
      radiusVal = radiusOrOpts.radius ?? 15;
      motionModelVal = radiusOrOpts.motion_model ?? motion_model;
      borderModeVal = radiusOrOpts.border_mode ?? border_mode;
      cropRatioVal = radiusOrOpts.crop_ratio ?? crop_ratio;
    } else {
      radiusVal = radiusOrOpts;
    }
    const stacked = stackFramesInput(frames, 'stabilize_frame_sequence');
    try {
      return withWasmInput(mod, stacked, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.tracking_stabilize_frame_sequence(
            ptr,
            dt,
            sh,
            Math.trunc(radiusVal),
            motionModelVal,
            borderModeVal,
            Number(cropRatioVal),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function warp_flow(
    image: ArrayInput,
    flow: ArrayInput,
    borderModeOrOpts: BorderMode | string | WarpFlowOptions = 'nearest',
    cval = 0.0,
  ): NDArray {
    let borderModeVal: string = 'nearest';
    let cvalVal = cval;
    if (isOptionsObject(borderModeOrOpts)) {
      borderModeVal = borderModeOrOpts.border_mode ?? 'nearest';
      cvalVal = borderModeOrOpts.cval ?? cval;
    } else {
      borderModeVal = borderModeOrOpts;
    }
    try {
      return withWasmInput(mod, image, (imgPtr, imgDt, imgSh) =>
        withWasmInput(mod, flow, (flowPtr, flowDt, flowSh) =>
          readOutputArray(
            mod,
            mod.tracking_warp_flow(
              imgPtr,
              imgDt,
              imgSh,
              flowPtr,
              flowDt,
              flowSh,
              borderModeVal,
              Number(cvalVal),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function interpolate_frame_flow(
    frame0: ArrayInput,
    frame1: ArrayInput,
    flow01OrOpts: ArrayInput | null | InterpolateFrameFlowOptions = null,
    flow10: ArrayInput | null = null,
    t = 0.5,
  ): NDArray {
    let flow01Val: ArrayInput | null = null;
    let flow10Val: ArrayInput | null = flow10;
    let tVal = t;
    if (isPlainOptions(flow01OrOpts)) {
      const opts = flow01OrOpts as InterpolateFrameFlowOptions;
      flow01Val = opts.flow01 ?? null;
      flow10Val = opts.flow10 ?? flow10;
      tVal = opts.t ?? t;
    } else {
      flow01Val = flow01OrOpts;
    }
    try {
      return withWasmInput(mod, frame0, (f0Ptr, f0Dt, f0Sh) =>
        withWasmInput(mod, frame1, (f1Ptr, f1Dt, f1Sh) =>
          withOptionalInputBuffer(mod, flow01Val, (f01Ptr, f01Dt, f01Sh, f01Arr) =>
            withOptionalInputBuffer(mod, flow10Val, (f10Ptr, f10Dt, f10Sh, f10Arr) =>
              readOutputArray(
                mod,
                mod.tracking_interpolate_frame_flow(
                  f0Ptr, f0Dt, f0Sh,
                  f1Ptr, f1Dt, f1Sh,
                  f01Arr !== null, f01Ptr, f01Dt, f01Sh,
                  f10Arr !== null, f10Ptr, f10Dt, f10Sh,
                  Number(tVal),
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

  function decodeShiftOptions(
    maxItersOrOpts: number | MeanShiftOptions | CamShiftOptions,
    epsArg: number,
  ): { max_iters: number; eps: number } {
    if (isOptionsObject(maxItersOrOpts)) {
      return {
        max_iters: maxItersOrOpts.max_iters ?? 10,
        eps: maxItersOrOpts.eps ?? epsArg,
      };
    }
    return { max_iters: maxItersOrOpts, eps: epsArg };
  }

  function mean_shift_track(
    prob_image: ArrayInput,
    window: BBoxInput,
    maxItersOrOpts: number | MeanShiftOptions = 10,
    epsArg = 1.0,
  ): [BBoxTuple, number] {
    const [x, y, w, h] = parseBBox(window, 'window');
    const { max_iters, eps } = decodeShiftOptions(maxItersOrOpts, epsArg);
    try {
      const res = withWasmInput(mod, prob_image, (ptr, dt, sh) =>
        mod.tracking_mean_shift_track(ptr, dt, sh, x, y, w, h, Math.trunc(max_iters), Number(eps)),
      );
      return [[res.x, res.y, res.w, res.h], res.iters];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function camshift(
    prob_image: ArrayInput,
    window: BBoxInput,
    maxItersOrOpts: number | CamShiftOptions = 10,
    epsArg = 1.0,
  ): CamShiftResult {
    const [x, y, w, h] = parseBBox(window, 'window');
    const { max_iters, eps } = decodeShiftOptions(maxItersOrOpts, epsArg);
    try {
      const res = withWasmInput(mod, prob_image, (ptr, dt, sh) =>
        mod.tracking_camshift(ptr, dt, sh, x, y, w, h, Math.trunc(max_iters), Number(eps)),
      );
      return [[[res.cx, res.cy], [res.ellW, res.ellH], res.angleDeg], [res.x, res.y, res.w, res.h]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    KalmanFilter: BoundKalmanFilter,
    ExtendedKalmanFilter: BoundExtendedKalmanFilter,
    UnscentedKalmanFilter: BoundUnscentedKalmanFilter,
    BackgroundSubtractorMOG2: BoundBackgroundSubtractorMOG2,
    BackgroundSubtractorKNN: BoundBackgroundSubtractorKNN,
    TrackerMOSSE: BoundTrackerMOSSE,
    TrackerKCF: BoundTrackerKCF,
    TrackerCSRT: BoundTrackerCSRT,
    MultiObjectTracker: BoundMultiObjectTracker,
    camshift,
    estimate_camera_trajectory,
    interpolate_frame_flow,
    mean_shift_track,
    smooth_camera_trajectory,
    stabilize_frame_sequence,
    warp_flow,
  };
}
