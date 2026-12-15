import { isOptionsObject } from '../helpers.js';
import {
  HeapNDArray,
  NDArray,
  NDArrayInput,
  allocTypedArray,
  asNDArray,
  readOutputArray,
  readOutputArrayList,
  toVecInt,
  translateWasmError,
  withInputBuffer,
  withWasmInput,
  withOptionalInputBuffer,
} from '../ndarray.js';
import { AnyTypedArray, DTypeName, SlimCVWasmModule } from '../types.js';

export type ArrayLikeInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export class FailedEstimation {
  readonly ok = false;
  readonly failed = true;
  readonly message: string;

  constructor(message: string) {
    this.message = message;
  }

  valueOf(): boolean {
    return false;
  }

  toString(): string {
    return this.message;
  }
}

// ---------- Small Linear Algebra Helpers (for estimation & model composition) ----------

function matMul(A: Float64Array, B: Float64Array, m: number, k: number, n: number): Float64Array {
  const C = new Float64Array(m * n);
  for (let i = 0; i < m; ++i) {
    for (let p = 0; p < k; ++p) {
      const a = A[i * k + p];
      for (let j = 0; j < n; ++j) {
        C[i * n + j] += a * B[p * n + j];
      }
    }
  }
  return C;
}

function matTranspose(A: Float64Array, m: number, n: number): Float64Array {
  const T = new Float64Array(n * m);
  for (let i = 0; i < m; ++i) {
    for (let j = 0; j < n; ++j) {
      T[j * m + i] = A[i * n + j];
    }
  }
  return T;
}

function matInv(A: Float64Array, n: number): Float64Array {
  const M = new Float64Array(n * n * 2);
  for (let i = 0; i < n; ++i) {
    for (let j = 0; j < n; ++j) {
      M[i * 2 * n + j] = A[i * n + j];
    }
    M[i * 2 * n + (n + i)] = 1.0;
  }
  for (let i = 0; i < n; ++i) {
    let pivot = i;
    let maxVal = Math.abs(M[i * 2 * n + i]);
    for (let r = i + 1; r < n; ++r) {
      const v = Math.abs(M[r * 2 * n + i]);
      if (v > maxVal) {
        maxVal = v;
        pivot = r;
      }
    }
    if (maxVal === 0 || !Number.isFinite(maxVal)) {
      throw new Error('Singular matrix');
    }
    if (pivot !== i) {
      for (let c = 0; c < 2 * n; ++c) {
        const tmp = M[i * 2 * n + c];
        M[i * 2 * n + c] = M[pivot * 2 * n + c];
        M[pivot * 2 * n + c] = tmp;
      }
    }
    const diag = M[i * 2 * n + i];
    for (let c = 0; c < 2 * n; ++c) {
      M[i * 2 * n + c] /= diag;
    }
    for (let r = 0; r < n; ++r) {
      if (r === i) continue;
      const factor = M[r * 2 * n + i];
      if (factor === 0) continue;
      for (let c = 0; c < 2 * n; ++c) {
        M[r * 2 * n + c] -= factor * M[i * 2 * n + c];
      }
    }
  }
  const out = new Float64Array(n * n);
  for (let i = 0; i < n; ++i) {
    for (let j = 0; j < n; ++j) {
      out[i * n + j] = M[i * 2 * n + (n + j)];
    }
  }
  return out;
}

function matDet(A: Float64Array, n: number): number {
  const M = new Float64Array(A);
  let det = 1.0;
  for (let i = 0; i < n; ++i) {
    let pivot = i;
    let maxVal = Math.abs(M[i * n + i]);
    for (let r = i + 1; r < n; ++r) {
      const v = Math.abs(M[r * n + i]);
      if (v > maxVal) {
        maxVal = v;
        pivot = r;
      }
    }
    if (maxVal === 0) return 0.0;
    if (pivot !== i) {
      for (let c = i; c < n; ++c) {
        const tmp = M[i * n + c];
        M[i * n + c] = M[pivot * n + c];
        M[pivot * n + c] = tmp;
      }
      det = -det;
    }
    const diag = M[i * n + i];
    det *= diag;
    for (let r = i + 1; r < n; ++r) {
      const f = M[r * n + i] / diag;
      for (let c = i + 1; c < n; ++c) {
        M[r * n + c] -= f * M[i * n + c];
      }
    }
  }
  return det;
}

// One-sided Jacobi SVD for m x n matrix A (thin/full U, singular values S, Vt).
function svd(A: Float64Array, m: number, n: number): {
  U: Float64Array;
  S: Float64Array;
  Vt: Float64Array;
  uRows: number;
  uCols: number;
} {
  if (m < n) {
    const At = matTranspose(A, m, n);
    const res = svd(At, n, m);
    // A = V * S * Ut; pad U to m x m if needed
    const Ut = matTranspose(res.U, n, m); // m x n
    // Full m x m V_full via Gram-Schmidt if m > res.uCols
    const V = matTranspose(res.Vt, m, m); // actually m x m
    return {
      U: V,
      S: res.S,
      Vt: Ut,
      uRows: m,
      uCols: m,
    };
  }
  // m >= n: columns of W start as A, orthogonalized by Jacobi rotations
  const W = new Float64Array(A); // m x n
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; ++i) V[i * n + i] = 1.0;

  const maxSweeps = 60;
  for (let sweep = 0; sweep < maxSweeps; ++sweep) {
    let converged = true;
    for (let p = 0; p < n - 1; ++p) {
      for (let q = p + 1; q < n; ++q) {
        let app = 0.0;
        let aqq = 0.0;
        let apq = 0.0;
        for (let i = 0; i < m; ++i) {
          const wp = W[i * n + p];
          const wq = W[i * n + q];
          app += wp * wp;
          aqq += wq * wq;
          apq += wp * wq;
        }
        if (Math.abs(apq) <= 1e-15 * Math.sqrt(app * aqq)) continue;
        converged = false;
        const tau = (aqq - app) / (2.0 * apq);
        const t = tau >= 0
          ? 1.0 / (tau + Math.sqrt(1.0 + tau * tau))
          : -1.0 / (-tau + Math.sqrt(1.0 + tau * tau));
        const c = 1.0 / Math.sqrt(1.0 + t * t);
        const s = t * c;
        for (let i = 0; i < m; ++i) {
          const wp = W[i * n + p];
          const wq = W[i * n + q];
          W[i * n + p] = c * wp - s * wq;
          W[i * n + q] = s * wp + c * wq;
        }
        for (let i = 0; i < n; ++i) {
          const vp = V[i * n + p];
          const vq = V[i * n + q];
          V[i * n + p] = c * vp - s * vq;
          V[i * n + q] = s * vp + c * vq;
        }
      }
    }
    if (converged) break;
  }

  const norms = new Float64Array(n);
  const order = Array.from({ length: n }, (_, i) => i);
  for (let j = 0; j < n; ++j) {
    let ss = 0.0;
    for (let i = 0; i < m; ++i) ss += W[i * n + j] * W[i * n + j];
    norms[j] = Math.sqrt(ss);
  }
  order.sort((a, b) => norms[b] - norms[a]);

  const S = new Float64Array(n);
  const U = new Float64Array(m * n);
  const Vt = new Float64Array(n * n);
  for (let idx = 0; idx < n; ++idx) {
    const j = order[idx];
    const sig = norms[j];
    S[idx] = sig;
    if (sig > 1e-15) {
      for (let i = 0; i < m; ++i) U[i * n + idx] = W[i * n + j] / sig;
    } else {
      U[idx * n + idx] = 1.0;
    }
    for (let i = 0; i < n; ++i) Vt[idx * n + i] = V[i * n + j];
  }
  return { U, S, Vt, uRows: m, uCols: n };
}

function centerAndNormalizePoints(pts: Float64Array, n: number, d: number): {
  matrix: Float64Array;
  normalized: Float64Array;
} | null {
  const step = d + 1;
  const centroid = new Float64Array(d);
  for (let i = 0; i < n; ++i) {
    for (let k = 0; k < d; ++k) centroid[k] += pts[i * d + k];
  }
  for (let k = 0; k < d; ++k) centroid[k] /= n;

  let sumSq = 0.0;
  for (let i = 0; i < n; ++i) {
    for (let k = 0; k < d; ++k) {
      const c = pts[i * d + k] - centroid[k];
      sumSq += c * c;
    }
  }
  const rms = Math.sqrt(sumSq / (n * d));
  if (rms === 0 || !Number.isFinite(rms)) return null;

  const matrix = new Float64Array(step * step);
  for (let k = 0; k < d; ++k) {
    matrix[k * step + k] = 1.0 / rms;
    matrix[k * step + d] = -centroid[k] / rms;
  }
  matrix[d * step + d] = 1.0;

  const normalized = new Float64Array(n * d);
  for (let i = 0; i < n; ++i) {
    for (let k = 0; k < d; ++k) {
      normalized[i * d + k] = (pts[i * d + k] - centroid[k]) / rms;
    }
  }
  return { matrix, normalized };
}

function umeyama(src: Float64Array, dst: Float64Array, num: number, dim: number, estimateScale: boolean): Float64Array {
  const step = dim + 1;
  const srcMean = new Float64Array(dim);
  const dstMean = new Float64Array(dim);
  for (let i = 0; i < num; ++i) {
    for (let k = 0; k < dim; ++k) {
      srcMean[k] += src[i * dim + k];
      dstMean[k] += dst[i * dim + k];
    }
  }
  for (let k = 0; k < dim; ++k) {
    srcMean[k] /= num;
    dstMean[k] /= num;
  }

  const A = new Float64Array(dim * dim);
  let srcVarSum = 0.0;
  for (let i = 0; i < num; ++i) {
    for (let r = 0; r < dim; ++r) {
      const dr = dst[i * dim + r] - dstMean[r];
      const sr = src[i * dim + r] - srcMean[r];
      srcVarSum += sr * sr;
      for (let c = 0; c < dim; ++c) {
        A[r * dim + c] += dr * (src[i * dim + c] - srcMean[c]);
      }
    }
  }
  srcVarSum /= num;
  for (let i = 0; i < dim * dim; ++i) A[i] /= num;

  const d = new Float64Array(dim).fill(1.0);
  if (matDet(A, dim) < 0) d[dim - 1] = -1.0;

  const { U, S, Vt } = svd(A, dim, dim);
  const tol = S[0] * dim * Number.EPSILON;
  let rank = 0;
  for (let i = 0; i < dim; ++i) if (S[i] > tol) rank++;

  const T = new Float64Array(step * step);
  if (rank === 0) {
    T.fill(Number.NaN);
    return T;
  }
  if (rank === dim - 1) {
    if (matDet(U, dim) * matDet(Vt, dim) > 0) {
      const R = matMul(U, Vt, dim, dim, dim);
      for (let r = 0; r < dim; ++r) {
        for (let c = 0; c < dim; ++c) T[r * step + c] = R[r * dim + c];
      }
    } else {
      d[dim - 1] = -1.0;
      const UD = new Float64Array(dim * dim);
      for (let r = 0; r < dim; ++r) {
        for (let c = 0; c < dim; ++c) UD[r * dim + c] = U[r * dim + c] * d[c];
      }
      const R = matMul(UD, Vt, dim, dim, dim);
      for (let r = 0; r < dim; ++r) {
        for (let c = 0; c < dim; ++c) T[r * step + c] = R[r * dim + c];
      }
    }
  } else {
    const UD = new Float64Array(dim * dim);
    for (let r = 0; r < dim; ++r) {
      for (let c = 0; c < dim; ++c) UD[r * dim + c] = U[r * dim + c] * d[c];
    }
    const R = matMul(UD, Vt, dim, dim, dim);
    for (let r = 0; r < dim; ++r) {
      for (let c = 0; c < dim; ++c) T[r * step + c] = R[r * dim + c];
    }
  }

  let scale = 1.0;
  if (estimateScale) {
    let sd = 0.0;
    for (let i = 0; i < dim; ++i) sd += S[i] * d[i];
    scale = sd / srcVarSum;
  }

  for (let r = 0; r < dim; ++r) {
    let shift = dstMean[r];
    for (let c = 0; c < dim; ++c) {
      shift -= scale * T[r * step + c] * srcMean[c];
      T[r * step + c] *= scale;
    }
    T[r * step + dim] = shift;
  }
  T[dim * step + dim] = 1.0;
  return T;
}

function eulerXYZ(angles: number[]): Float64Array {
  const [rx, ry, rz] = angles;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  const Rx = new Float64Array([1, 0, 0, 0, cx, -sx, 0, sx, cx]);
  const Ry = new Float64Array([cy, 0, sy, 0, 1, 0, -sy, 0, cy]);
  const Rz = new Float64Array([cz, -sz, 0, sz, cz, 0, 0, 0, 1]);
  return matMul(matMul(Rx, Ry, 3, 3, 3), Rz, 3, 3, 3);
}

function eyeMatrix(n: number): Float64Array {
  const m = new Float64Array(n * n);
  for (let i = 0; i < n; ++i) m[i * n + i] = 1.0;
  return m;
}

function toF64Coords(input: ArrayLikeInput): NDArray {
  let arr = asNDArray(input);
  if (arr.ndim === 1) {
    arr = arr.reshape(1, arr.shape[0]);
  }
  return arr.dtype === 'float64' ? arr : arr.astype('float64');
}

function euclideanResiduals2D(pred: NDArray, dst: NDArray): NDArray {
  const n = pred.shape[0];
  const out = new Float64Array(n);
  for (let i = 0; i < n; ++i) {
    const dx = (pred.data as Float64Array)[2 * i] - (dst.data as Float64Array)[2 * i];
    const dy = (pred.data as Float64Array)[2 * i + 1] - (dst.data as Float64Array)[2 * i + 1];
    out[i] = Math.hypot(dx, dy);
  }
  return new NDArray(out, [n], 'float64');
}

function isTransformLike(v: any): boolean {
  return v !== null && v !== undefined && (typeof v === 'function' || typeof v === 'object') &&
    (v.params instanceof NDArray || typeof v.__call__ === 'function');
}

function resolveInterpolationOrder(img: NDArray, order: number | null): number {
  return order === null ? (img.dtype === 'bool' ? 0 : 1) : order;
}

export interface ResizeOptions {
  order?: number | null;
  mode?: string;
  cval?: number;
  clip?: boolean;
  preserve_range?: boolean;
  anti_aliasing?: boolean | null;
  anti_aliasing_sigma?: number | number[] | null;
}

export interface RescaleOptions extends ResizeOptions {
  channel_axis?: number | null;
}

export interface PyramidOptions {
  downscale?: number;
  upscale?: number;
  max_layer?: number;
  sigma?: number | null;
  order?: number;
  mode?: string;
  cval?: number;
  preserve_range?: boolean;
  channel_axis?: number | null;
}

export interface WarpOptions {
  map_args?: Record<string, any> | any[] | null;
  output_shape?: number[] | null;
  order?: number | null;
  mode?: string;
  cval?: number;
  clip?: boolean;
  preserve_range?: boolean;
}

export interface RotateOptions {
  resize?: boolean;
  center?: number[] | null;
  order?: number | null;
  mode?: string;
  cval?: number;
  clip?: boolean;
  preserve_range?: boolean;
}

export interface SwirlOptions {
  center?: number[] | null;
  strength?: number;
  radius?: number;
  rotation?: number;
  output_shape?: number[] | null;
  order?: number | null;
  mode?: string;
  cval?: number;
  clip?: boolean;
  preserve_range?: boolean;
}

export interface WarpPolarOptions {
  center?: number[] | null;
  radius?: number | null;
  output_shape?: number[] | null;
  scaling?: 'linear' | 'log';
  channel_axis?: number | null;
  order?: number | null;
  mode?: string;
  cval?: number;
  clip?: boolean;
  preserve_range?: boolean;
}

export interface CylindricalWarpOptions {
  center?: [number, number] | readonly number[] | null;
  order?: number | string;
  mode?: string;
  cval?: number;
}

export type SphericalWarpOptions = CylindricalWarpOptions;

export interface StitchPanoramaOptions {
  focal_length?: number | null;
  projection?: 'cylindrical' | 'spherical' | 'planar' | string;
  blend_levels?: number;
  gain_comp?: boolean;
  seam_method?: 'graphcut' | 'voronoi' | string;
}

export interface IradonFdkOptions {
  dso?: number;
  dsd?: number;
  volume_shape?: [number, number, number] | readonly number[] | null;
  filter_name?: 'ramp' | 'shepp-logan' | 'shepp_logan' | 'cosine' | 'hamming' | 'hann' | 'none' | string | null;
}

export interface IradonCgls3dOptions {
  dso?: number;
  dsd?: number;
  volume_shape?: [number, number, number] | readonly number[] | null;
  num_iter?: number;
  damping?: number;
}

export interface EstimateSkewAngleOptions {
  max_angle?: number;
  coarse_step?: number;
  fine_step?: number;
}

export interface DeskewDocumentOptions {
  angle?: number | null;
  max_angle?: number;
  border_mode?: string;
  cval?: number;
}

export interface DetectDocumentQuadOptions {
  min_area_ratio?: number;
}

export interface WarpDocumentQuadOptions {
  output_shape?: readonly number[] | NDArray | null;
  order?: number | string;
  border_mode?: string;
  cval?: number;
}

export interface DewarpPageOptions {
  baselines?: readonly NDArrayInput[] | NDArray | HeapNDArray | null;
  num_cols?: number;
  num_rows?: number;
  cval?: number;
}

export type SeamEnergyMode = 'forward' | 'backward';

export interface SeamCarveOptions {
  energy_mode?: SeamEnergyMode | string;
  protect_mask?: NDArrayInput | null;
  remove_mask?: NDArrayInput | null;
}

export type MlsMode = 'affine' | 'similarity' | 'rigid';

export interface WarpMlsOptions {
  mode?: MlsMode | string;
  alpha?: number;
  grid_step?: number;
}

export interface TraceContoursBezierOptions {
  turdsize?: number;
  alphamax?: number;
  opttolerance?: number;
}

type WasmExt = SlimCVWasmModule & {
  transform_seam_carve(
    imgPtr: number,
    imgDt: number,
    imgSh: any,
    targetHeight: number,
    targetWidth: number,
    energyMode: string,
    hasProtect: boolean,
    protectPtr: number,
    protectDt: number,
    protectSh: any,
    hasRemove: boolean,
    removePtr: number,
    removeDt: number,
    removeSh: any,
  ): any;
  transform_warp_mls(
    imgPtr: number,
    imgDt: number,
    imgSh: any,
    srcPtr: number,
    srcDt: number,
    srcSh: any,
    dstPtr: number,
    dstDt: number,
    dstSh: any,
    modeStr: string,
    alpha: number,
    gridStep: number,
  ): any;
  transform_trace_contours_bezier(
    maskPtr: number,
    maskDt: number,
    maskSh: any,
    turdsize: number,
    alphamax: number,
    opttolerance: number,
  ): {
    control_points: any;
    offsets: any;
    is_hole: any;
  };
};

export function createTransformModule(mod: SlimCVWasmModule) {
  const ext = mod as WasmExt;
  const vecDoublePool: any[] = [];
  let emptyVecDouble: any;
  let defaultRadonThetaVec: any;

  function acquireVecDouble(len: number): any {
    const vec = vecDoublePool.pop() ?? new mod.VectorDouble();
    try {
      if (vec.size() !== len) {
        vec.resize(len, 0);
      }
      return vec;
    } catch (err) {
      vec.delete();
      throw err;
    }
  }

  function releaseVecDouble(vec: any): void {
    if (vecDoublePool.length < 16) {
      vecDoublePool.push(vec);
    } else {
      vec.delete();
    }
  }

  function withVecDouble<T>(vals: ArrayLike<number>, fn: (vec: any) => T): T {
    const len = vals.length;
    const vec = acquireVecDouble(len);
    try {
      for (let i = 0; i < len; ++i) {
        vec.set(i, vals[i]);
      }
      return fn(vec);
    } finally {
      releaseVecDouble(vec);
    }
  }

  function getEmptyVecDouble(): any {
    return (emptyVecDouble ??= new mod.VectorDouble());
  }

  function getDefaultRadonThetaVec(): any {
    if (!defaultRadonThetaVec) {
      const vec = new mod.VectorDouble();
      vec.resize(180, 0);
      for (let i = 0; i < 180; ++i) vec.set(i, i);
      defaultRadonThetaVec = vec;
    }
    return defaultRadonThetaVec;
  }

  function matrix_transform(coords: ArrayLikeInput, matrix: ArrayLikeInput): NDArray {
    const pts = toF64Coords(coords);
    const mat = asNDArray(matrix).astype('float64');
    try {
      return withInputBuffer(mod, pts, (pPtr, pDt, pShape) =>
        withInputBuffer(mod, mat, (mPtr, mDt, mShape) =>
          readOutputArray(mod, mod.transform_projective_apply(pPtr, pDt, pShape, mPtr, mDt, mShape)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  // ---------- 9 Transform Classes ----------

  class ProjectiveTransform {
    params!: NDArray;

    constructor(matrix?: ArrayLikeInput | { matrix?: ArrayLikeInput | null; dimensionality?: number | null } | null,
                options: { dimensionality?: number | null } = {}) {
      let matArg: ArrayLikeInput | null | undefined = matrix as any;
      let dimArg = options.dimensionality ?? null;
      if (matrix && typeof matrix === 'object' && !(matrix instanceof NDArray) &&
          !Array.isArray(matrix) && !ArrayBuffer.isView(matrix)) {
        const opts = matrix as { matrix?: ArrayLikeInput | null; dimensionality?: number | null };
        matArg = opts.matrix ?? null;
        dimArg = opts.dimensionality ?? dimArg;
      }

      let matArr: NDArray;
      if (matArg === null || matArg === undefined) {
        const d = dimArg ?? 2;
        matArr = new NDArray(eyeMatrix(d + 1), [d + 1, d + 1], 'float64');
      } else {
        matArr = asNDArray(matArg).astype('float64');
      }
      if (matArr.ndim !== 2 || matArr.shape[0] !== matArr.shape[1]) {
        throw new Error('Invalid shape of transformation matrix');
      }
      if (dimArg !== null && dimArg !== matArr.shape[0] - 1) {
        throw new Error(`Dimensionality ${dimArg} does not match matrix`);
      }
      if (matArr.shape[0] - 1 < 2) {
        throw new Error('Input should result in transform of >=2D');
      }

      const selfCallable = ((coords: ArrayLikeInput) => selfCallable.__call__(coords)) as any;
      Object.setPrototypeOf(selfCallable, new.target.prototype);
      selfCallable.params = matArr;
      return selfCallable;
    }

    get dimensionality(): number {
      return this.params.shape[0] - 1;
    }

    get inverse(): this {
      const n = this.params.shape[0];
      const invData = matInv(this.params.data as Float64Array, n);
      const Ctor = this.constructor as any;
      return new Ctor(new NDArray(invData, [n, n], 'float64'));
    }

    __call__(coords: ArrayLikeInput): NDArray {
      return matrix_transform(coords, this.params);
    }

    apply(coords: ArrayLikeInput): NDArray {
      return this.__call__(coords);
    }

    residuals(src: ArrayLikeInput, dst: ArrayLikeInput): NDArray {
      const s = toF64Coords(src);
      const d = toF64Coords(dst);
      const pred = this.__call__(s);
      const n = pred.shape[0];
      const dims = pred.shape[1];
      const out = new Float64Array(n);
      const pData = pred.data as Float64Array;
      const dData = d.data as Float64Array;
      for (let i = 0; i < n; ++i) {
        let sum = 0.0;
        for (let k = 0; k < dims; ++k) {
          const diff = pData[i * dims + k] - dData[i * dims + k];
          sum += diff * diff;
        }
        out[i] = Math.sqrt(sum);
      }
      return new NDArray(out, [n], 'float64');
    }

    add(other: ProjectiveTransform): ProjectiveTransform {
      const n = this.params.shape[0];
      const prod = matMul(other.params.data as Float64Array, this.params.data as Float64Array, n, n, n);
      const Ctor = this.constructor === other.constructor ? (this.constructor as any) : ProjectiveTransform;
      return new Ctor(new NDArray(prod, [n, n], 'float64'));
    }

    static identity(dimensionality: number | null = null): any {
      const d = dimensionality ?? 2;
      return new (this as any)(new NDArray(eyeMatrix(d + 1), [d + 1, d + 1], 'float64'));
    }

    _isAffineOnly(): boolean {
      return false;
    }

    _estimate(src: ArrayLikeInput, dst: ArrayLikeInput, weights: ArrayLikeInput | null = null): string | null {
      const sArr = toF64Coords(src);
      const dArr = toF64Coords(dst);
      const n = sArr.shape[0];
      const d = sArr.shape[1];
      const step = d + 1;
      const failMat = new Float64Array(step * step).fill(Number.NaN);

      const sn = centerAndNormalizePoints(sArr.data as Float64Array, n, d);
      const dn = centerAndNormalizePoints(dArr.data as Float64Array, n, d);
      if (!sn || !dn) {
        this.params = new NDArray(failMat, [step, step], 'float64');
        return 'Scaling generated NaN values';
      }

      const affine = this._isAffineOnly();
      const cols = affine ? d * step + 1 : step * step;
      const rows = n * d;
      const A = new Float64Array(rows * cols);
      let wSqrt: Float64Array | null = null;
      if (weights !== null && weights !== undefined) {
        const wArr = asNDArray(weights).astype('float64');
        const wData = wArr.data as Float64Array;
        let wMax = 0.0;
        for (let i = 0; i < wData.length; ++i) wMax = Math.max(wMax, wData[i]);
        wSqrt = new Float64Array(n);
        for (let i = 0; i < n; ++i) wSqrt[i] = Math.sqrt(wData[i] / wMax);
      }

      for (let ddim = 0; ddim < d; ++ddim) {
        for (let i = 0; i < n; ++i) {
          const row = ddim * n + i;
          const wt = wSqrt ? wSqrt[i] : 1.0;
          const start = ddim * step;
          for (let k = 0; k < d; ++k) {
            A[row * cols + start + k] = sn.normalized[i * d + k] * wt;
          }
          A[row * cols + start + d] = wt;
          if (!affine) {
            for (let k = 0; k < d; ++k) {
              A[row * cols + d * step + k] = -sn.normalized[i * d + k] * dn.normalized[i * d + ddim] * wt;
            }
          }
          A[row * cols + cols - 1] = -dn.normalized[i * d + ddim] * wt;
        }
      }

      const { Vt } = svd(A, rows, cols);
      const lastRow = Vt.subarray((cols - 1) * cols, cols * cols);
      const lastElem = lastRow[cols - 1];
      if (Math.abs(lastElem) < 1e-10) {
        this.params = new NDArray(failMat, [step, step], 'float64');
        return 'Right singular vector has 0 final element';
      }
      const H = eyeMatrix(step);
      for (let k = 0; k < cols - 1; ++k) {
        H[k] = -lastRow[k] / lastElem;
      }
      const denorm = matMul(matMul(matInv(dn.matrix, step), H, step, step, step), sn.matrix, step, step, step);
      const denom = denorm[step * step - 1];
      for (let k = 0; k < step * step; ++k) denorm[k] /= denom;
      this.params = new NDArray(denorm, [step, step], 'float64');
      return null;
    }

    estimate(src: ArrayLikeInput, dst: ArrayLikeInput, weights: ArrayLikeInput | null = null): boolean {
      return this._estimate(src, dst, weights) === null;
    }

    static from_estimate(src: ArrayLikeInput, dst: ArrayLikeInput, weights: ArrayLikeInput | null = null): any {
      const sArr = toF64Coords(src);
      const tf = (this as any).identity(sArr.shape[1]);
      const msg = tf._estimate(sArr, dst, weights);
      return msg === null ? tf : new FailedEstimation(`${this.name}: ${msg}`);
    }
  }

  class AffineTransform extends ProjectiveTransform {
    constructor(
      matrix?: ArrayLikeInput | {
        matrix?: ArrayLikeInput | null;
        scale?: number | number[] | null;
        shear?: number | number[] | null;
        rotation?: number | null;
        translation?: number[] | null;
        dimensionality?: number | null;
      } | null,
      options: {
        scale?: number | number[] | null;
        shear?: number | number[] | null;
        rotation?: number | null;
        translation?: number[] | null;
        dimensionality?: number | null;
      } = {},
    ) {
      let matArg: ArrayLikeInput | null | undefined = matrix as any;
      let opts = options;
      if (matrix && typeof matrix === 'object' && !(matrix instanceof NDArray) &&
          !Array.isArray(matrix) && !ArrayBuffer.isView(matrix)) {
        const mObj = matrix as any;
        opts = mObj;
        matArg = mObj.matrix ?? null;
      }
      const { scale = null, shear = null, rotation = null, translation = null, dimensionality = null } = opts;
      const hasImplicit = scale !== null || shear !== null || rotation !== null || translation !== null;
      if (hasImplicit) {
        if (matArg !== null && matArg !== undefined) {
          throw new Error('Do not specify any implicit parameters when matrix is specified.');
        }
        if (dimensionality !== null && dimensionality > 2) {
          throw new Error('Implicit parameters only valid for 2D transforms');
        }
        const [sx, sy] = scale === null ? [1, 1] : Array.isArray(scale) ? scale : [scale, scale];
        const rot = rotation ?? 0;
        const [shx, shy] = shear === null ? [0, 0] : Array.isArray(shear) ? shear : [shear, 0];
        const [tx, ty] = translation ?? [0, 0];
        const a0 = sx * (Math.cos(rot) + Math.tan(shy) * Math.sin(rot));
        const a1 = -sy * (Math.tan(shx) * Math.cos(rot) + Math.sin(rot));
        const b0 = sx * (Math.sin(rot) - Math.tan(shy) * Math.cos(rot));
        const b1 = -sy * (Math.tan(shx) * Math.sin(rot) - Math.cos(rot));
        matArg = new NDArray(new Float64Array([a0, a1, tx, b0, b1, ty, 0, 0, 1]), [3, 3], 'float64');
      }
      super(matArg, { dimensionality });
    }

    override _isAffineOnly(): boolean {
      return true;
    }

    get rotation(): number {
      if (this.dimensionality !== 2) throw new Error('rotation is only implemented for 2D transforms');
      const p = this.params.data as Float64Array;
      return Math.atan2(p[3], p[0]);
    }

    get shear(): number {
      if (this.dimensionality !== 2) throw new Error('shear is only implemented for 2D transforms');
      const p = this.params.data as Float64Array;
      const beta = Math.atan2(-p[1], p[4]);
      return beta - this.rotation;
    }

    get scale(): NDArray {
      const d = this.dimensionality;
      const step = d + 1;
      const p = this.params.data as Float64Array;
      const ss = new Float64Array(d);
      for (let col = 0; col < d; ++col) {
        let sum = 0.0;
        for (let row = 0; row < step; ++row) sum += p[row * step + col] * p[row * step + col];
        ss[col] = sum;
      }
      if (d === 2) {
        const t = Math.tan(this.shear);
        ss[1] = ss[1] / (t * t + 1.0);
      }
      for (let k = 0; k < d; ++k) ss[k] = Math.sqrt(ss[k]);
      return new NDArray(ss, [d], 'float64');
    }

    get translation(): NDArray {
      const d = this.dimensionality;
      const step = d + 1;
      const p = this.params.data as Float64Array;
      const out = new Float64Array(d);
      for (let r = 0; r < d; ++r) out[r] = p[r * step + d];
      return new NDArray(out, [d], 'float64');
    }
  }

  class EuclideanTransform extends ProjectiveTransform {
    _estimateScale = false;

    constructor(
      matrix?: ArrayLikeInput | {
        matrix?: ArrayLikeInput | null;
        rotation?: number | number[] | null;
        translation?: number[] | null;
        dimensionality?: number | null;
      } | null,
      options: {
        rotation?: number | number[] | null;
        translation?: number[] | null;
        dimensionality?: number | null;
      } = {},
    ) {
      let matArg: ArrayLikeInput | null | undefined = matrix as any;
      let opts = options;
      if (matrix && typeof matrix === 'object' && !(matrix instanceof NDArray) &&
          !Array.isArray(matrix) && !ArrayBuffer.isView(matrix)) {
        const mObj = matrix as any;
        opts = mObj;
        matArg = mObj.matrix ?? null;
      }
      const { rotation = null, translation = null, dimensionality = null } = opts;
      if (rotation !== null || translation !== null) {
        if (matArg !== null && matArg !== undefined) {
          throw new Error('Do not specify any implicit parameters when matrix is specified.');
        }
        const nDims = rotation !== null
          ? (typeof rotation === 'number' ? 2 : rotation.length)
          : translation!.length;
        const step = nDims + 1;
        const m = eyeMatrix(step);
        if (nDims === 2) {
          const r = typeof rotation === 'number' ? rotation : 0;
          const c = Math.cos(r), s = Math.sin(r);
          m[0] = c; m[1] = -s;
          m[step] = s; m[step + 1] = c;
        } else if (nDims === 3) {
          const rotArr = Array.isArray(rotation) ? rotation : [0, 0, 0];
          const R = eulerXYZ(rotArr);
          for (let r = 0; r < 3; ++r) {
            for (let c = 0; c < 3; ++c) m[r * step + c] = R[r * 3 + c];
          }
        }
        if (translation !== null) {
          for (let r = 0; r < nDims; ++r) m[r * step + nDims] = translation[r];
        }
        matArg = new NDArray(m, [step, step], 'float64');
      }
      super(matArg, { dimensionality });
    }

    get rotation(): number | NDArray {
      const d = this.dimensionality;
      const p = this.params.data as Float64Array;
      if (d === 2) {
        return Math.atan2(p[3], p[4]);
      }
      if (d === 3) {
        const R = new Float64Array(9);
        for (let r = 0; r < 3; ++r) for (let c = 0; c < 3; ++c) R[r * 3 + c] = p[r * 4 + c];
        return new NDArray(R, [3, 3], 'float64');
      }
      throw new Error('Rotation only implemented for 2D and 3D transforms.');
    }

    get translation(): NDArray {
      const d = this.dimensionality;
      const step = d + 1;
      const p = this.params.data as Float64Array;
      const out = new Float64Array(d);
      for (let r = 0; r < d; ++r) out[r] = p[r * step + d];
      return new NDArray(out, [d], 'float64');
    }

    override _estimate(src: ArrayLikeInput, dst: ArrayLikeInput): string | null {
      const sArr = toF64Coords(src);
      const dArr = toF64Coords(dst);
      const dim = sArr.shape[1];
      const T = umeyama(sArr.data as Float64Array, dArr.data as Float64Array, sArr.shape[0], dim, this._estimateScale);
      this.params = new NDArray(T, [dim + 1, dim + 1], 'float64');
      for (let i = 0; i < T.length; ++i) {
        if (Number.isNaN(T[i])) return 'Poor conditioning for estimation';
      }
      return null;
    }

    override estimate(src: ArrayLikeInput, dst: ArrayLikeInput): boolean {
      return this._estimate(src, dst) === null;
    }

    static override from_estimate(src: ArrayLikeInput, dst: ArrayLikeInput): any {
      const sArr = toF64Coords(src);
      const tf = (this as any).identity(sArr.shape[1]);
      const msg = tf._estimate(sArr, dst);
      return msg === null ? tf : new FailedEstimation(`${this.name}: ${msg}`);
    }
  }

  class SimilarityTransform extends EuclideanTransform {
    override _estimateScale = true;

    constructor(
      matrix?: ArrayLikeInput | {
        matrix?: ArrayLikeInput | null;
        scale?: number | number[] | null;
        rotation?: number | number[] | null;
        translation?: number[] | null;
        dimensionality?: number | null;
      } | null,
      options: {
        scale?: number | number[] | null;
        rotation?: number | number[] | null;
        translation?: number[] | null;
        dimensionality?: number | null;
      } = {},
    ) {
      let matArg: ArrayLikeInput | null | undefined = matrix as any;
      let opts = options;
      if (matrix && typeof matrix === 'object' && !(matrix instanceof NDArray) &&
          !Array.isArray(matrix) && !ArrayBuffer.isView(matrix)) {
        const mObj = matrix as any;
        opts = mObj;
        matArg = mObj.matrix ?? null;
      }
      const { scale = null, rotation = null, translation = null, dimensionality = null } = opts;
      if (scale !== null || rotation !== null || translation !== null) {
        if (matArg !== null && matArg !== undefined) {
          throw new Error('Do not specify any implicit parameters when matrix is specified.');
        }
        const nDims = scale !== null && Array.isArray(scale)
          ? scale.length
          : rotation !== null
            ? (typeof rotation === 'number' ? 2 : rotation.length)
            : translation !== null
              ? translation.length
              : dimensionality ?? 2;
        const step = nDims + 1;
        const m = eyeMatrix(step);
        if (nDims === 2) {
          const r = typeof rotation === 'number' ? rotation : 0;
          const c = Math.cos(r), s = Math.sin(r);
          m[0] = c; m[1] = -s;
          m[step] = s; m[step + 1] = c;
        } else if (nDims === 3) {
          const rotArr = Array.isArray(rotation) ? rotation : [0, 0, 0];
          const R = eulerXYZ(rotArr);
          for (let r = 0; r < 3; ++r) {
            for (let c = 0; c < 3; ++c) m[r * step + c] = R[r * 3 + c];
          }
        }
        if (scale !== null && scale !== 1) {
          const sc = Array.isArray(scale) ? scale : new Array<number>(nDims).fill(scale);
          for (let r = 0; r < nDims; ++r) {
            for (let c = 0; c < nDims; ++c) m[r * step + c] *= sc[c];
          }
        }
        if (translation !== null) {
          for (let r = 0; r < nDims; ++r) m[r * step + nDims] = translation[r];
        }
        matArg = new NDArray(m, [step, step], 'float64');
      }
      super(matArg, { dimensionality });
    }

    get scale(): number {
      const d = this.dimensionality;
      const det = matDet(this.params.data as Float64Array, d + 1);
      if (d === 2) return Math.sqrt(det);
      if (d === 3) return Math.cbrt(det);
      throw new Error('Scale is only implemented for 2D and 3D.');
    }
  }

  class FundamentalMatrixTransform {
    params!: NDArray;
    scaling = 0;

    constructor(matrix?: ArrayLikeInput | { matrix?: ArrayLikeInput | null; dimensionality?: number | null } | null,
                options: { dimensionality?: number | null } = {}) {
      let matArg: ArrayLikeInput | null | undefined = matrix as any;
      let dimArg = options.dimensionality ?? null;
      if (matrix && typeof matrix === 'object' && !(matrix instanceof NDArray) &&
          !Array.isArray(matrix) && !ArrayBuffer.isView(matrix)) {
        const opts = matrix as any;
        matArg = opts.matrix ?? null;
        dimArg = opts.dimensionality ?? dimArg;
      }
      if (dimArg !== null && dimArg !== 2) {
        throw new Error('FundamentalMatrixTransform is only defined for 2D');
      }
      const mat = matArg !== null && matArg !== undefined
        ? asNDArray(matArg).astype('float64')
        : new NDArray(eyeMatrix(3), [3, 3], 'float64');
      if (mat.ndim !== 2 || mat.shape[0] !== 3 || mat.shape[1] !== 3) {
        throw new Error('Invalid shape of transformation matrix');
      }
      const selfCallable = ((coords: ArrayLikeInput) => selfCallable.__call__(coords)) as any;
      Object.setPrototypeOf(selfCallable, new.target.prototype);
      selfCallable.params = mat;
      return selfCallable;
    }

    get dimensionality(): number {
      return 2;
    }

    get inverse(): this {
      const Ctor = this.constructor as any;
      return new Ctor(this.params.transpose());
    }

    __call__(coords: ArrayLikeInput): NDArray {
      const pts = toF64Coords(coords);
      try {
        return withInputBuffer(mod, pts, (pPtr, pDt, pShape) =>
          withInputBuffer(mod, this.params, (mPtr, mDt, mShape) =>
            readOutputArray(mod, mod.transform_epipolar_lines(pPtr, pDt, pShape, mPtr, mDt, mShape)),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    residuals(src: ArrayLikeInput, dst: ArrayLikeInput): NDArray {
      const s = toF64Coords(src);
      const d = toF64Coords(dst);
      try {
        return withInputBuffer(mod, s, (sPtr, sDt, sShape) =>
          withInputBuffer(mod, d, (dPtr, dDt, dShape) =>
            withInputBuffer(mod, this.params, (mPtr, mDt, mShape) =>
              readOutputArray(
                mod,
                mod.transform_epipolar_residuals(sPtr, sDt, sShape, dPtr, dDt, dShape, mPtr, mDt, mShape),
              ),
            ),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    _isEssential(): boolean {
      return false;
    }

    _estimate(src: ArrayLikeInput, dst: ArrayLikeInput): string | null {
      const s = toF64Coords(src);
      const d = toF64Coords(dst);
      if (s.shape[0] < 8) return 'Need at least 8 points to estimate fundamental matrix';
      try {
        const parts = withInputBuffer(mod, s, (sPtr, sDt, sShape) =>
          withInputBuffer(mod, d, (dPtr, dDt, dShape) =>
            readOutputArrayList(mod, mod.transform_epipolar_constraints(sPtr, sDt, sShape, dPtr, dDt, dShape, this.scaling)),
          ),
        );
        if (parts.length !== 3) return 'Scaling failed for input points';
        const [equations, srcMat, dstMat] = parts;
        const rows = equations.shape[0];
        const { S, Vt } = svd(equations.data as Float64Array, rows, 9);
        const checkIdx = S.length === 8 ? 7 : 7;
        if (S[checkIdx] <= S[0] * 1e-10) {
          // Proceed with normalized constraint matrix
        }
        const fNorm = new NDArray(Vt.subarray(8 * 9, 9 * 9).slice(), [3, 3], 'float64');
        const { U, S: s3, Vt: vt3 } = svd(fNorm.data as Float64Array, 3, 3);
        const uArr = new NDArray(U, [3, 3], 'float64');
        const sArr = new NDArray(s3, [3], 'float64');
        const vtArr = new NDArray(vt3, [3, 3], 'float64');

        this.params = withInputBuffer(mod, uArr, (uP, uDt, uSh) =>
          withInputBuffer(mod, sArr, (sP, sDt, sSh) =>
            withInputBuffer(mod, vtArr, (vP, vDt, vSh) =>
              withInputBuffer(mod, srcMat, (smP, smDt, smSh) =>
                withInputBuffer(mod, dstMat, (dmP, dmDt, dmSh) =>
                  readOutputArray(
                    mod,
                    mod.transform_epipolar_matrix(
                      uP, uDt, uSh, sP, sDt, sSh, vP, vDt, vSh,
                      smP, smDt, smSh, dmP, dmDt, dmSh, this._isEssential(),
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        return null;
      } catch (err) {
        return translateWasmError(mod, err).message;
      }
    }

    estimate(src: ArrayLikeInput, dst: ArrayLikeInput): boolean {
      return this._estimate(src, dst) === null;
    }

    static identity(dimensionality: number | null = null): any {
      if (dimensionality !== null && dimensionality !== 2) {
        throw new Error('FundamentalMatrixTransform only supports 2D');
      }
      return new (this as any)();
    }

    static from_estimate(src: ArrayLikeInput, dst: ArrayLikeInput): any {
      const tf = new (this as any)();
      const msg = tf._estimate(src, dst);
      return msg === null ? tf : new FailedEstimation(`${this.name}: ${msg}`);
    }
  }

  class EssentialMatrixTransform extends FundamentalMatrixTransform {
    constructor(
      optionsOrMatrix:
        | { rotation?: ArrayLikeInput | null; translation?: ArrayLikeInput | null; matrix?: ArrayLikeInput | null; dimensionality?: number | null }
        | ArrayLikeInput
        | null = null,
    ) {
      let matArg: ArrayLikeInput | null = null;
      let dimArg: number | null = null;
      if (optionsOrMatrix && typeof optionsOrMatrix === 'object' &&
          !(optionsOrMatrix instanceof NDArray) && !Array.isArray(optionsOrMatrix) &&
          !ArrayBuffer.isView(optionsOrMatrix)) {
        const opts = optionsOrMatrix as any;
        dimArg = opts.dimensionality ?? null;
        if (opts.rotation !== undefined && opts.rotation !== null &&
            opts.translation !== undefined && opts.translation !== null) {
          if (opts.matrix !== undefined && opts.matrix !== null) {
            throw new Error('Do not specify matrix with rotation/translation');
          }
          const R = asNDArray(opts.rotation).astype('float64');
          const t = asNDArray(opts.translation).astype('float64').data as Float64Array;
          const skew = new Float64Array([0, -t[2], t[1], t[2], 0, -t[0], -t[1], t[0], 0]);
          const E = matMul(skew, R.data as Float64Array, 3, 3, 3);
          matArg = new NDArray(E, [3, 3], 'float64');
        } else {
          matArg = opts.matrix ?? null;
        }
      } else {
        matArg = optionsOrMatrix as any;
      }
      super(matArg, { dimensionality: dimArg });
    }

    override _isEssential(): boolean {
      return true;
    }
  }

  class PolynomialTransform {
    params!: NDArray;

    constructor(params?: ArrayLikeInput | { params?: ArrayLikeInput | null; dimensionality?: number | null } | null,
                options: { dimensionality?: number | null } = {}) {
      let pArg: ArrayLikeInput | null | undefined = params as any;
      let dimArg = options.dimensionality ?? null;
      if (params && typeof params === 'object' && !(params instanceof NDArray) &&
          !Array.isArray(params) && !ArrayBuffer.isView(params)) {
        const opts = params as any;
        pArg = opts.params ?? null;
        dimArg = opts.dimensionality ?? dimArg;
      }
      if (dimArg !== null && dimArg !== 2) {
        throw new Error('PolynomialTransform is only defined for 2D');
      }
      const mat = pArg !== null && pArg !== undefined
        ? asNDArray(pArg).astype('float64')
        : new NDArray(new Float64Array([0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]), [2, 6], 'float64');
      if (mat.ndim !== 2 || mat.shape[0] !== 2) {
        throw new Error('Invalid shape of polynomial params');
      }
      const selfCallable = ((coords: ArrayLikeInput) => selfCallable.__call__(coords)) as any;
      Object.setPrototypeOf(selfCallable, new.target.prototype);
      selfCallable.params = mat;
      return selfCallable;
    }

    get inverse(): never {
      throw new Error('PolynomialTransform does not support inverse');
    }

    __call__(coords: ArrayLikeInput): NDArray {
      const pts = toF64Coords(coords);
      try {
        return withInputBuffer(mod, pts, (cPtr, cDt, cShape) =>
          withInputBuffer(mod, this.params, (pPtr, pDt, pShape) =>
            readOutputArray(mod, mod.transform_polynomial_apply(cPtr, cDt, cShape, pPtr, pDt, pShape)),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    residuals(src: ArrayLikeInput, dst: ArrayLikeInput): NDArray {
      const pred = this.__call__(src);
      return euclideanResiduals2D(pred, toF64Coords(dst));
    }

    _estimate(src: ArrayLikeInput, dst: ArrayLikeInput, order = 2, weights: ArrayLikeInput | null = null): string | null {
      const s = toF64Coords(src);
      const d = toF64Coords(dst);
      try {
        const eq = withInputBuffer(mod, s, (sPtr, sDt, sShape) =>
          withInputBuffer(mod, d, (dPtr, dDt, dShape) =>
            withOptionalInputBuffer(mod, weights, (wPtr, wDt, wShape, wArr) =>
              readOutputArray(
                mod,
                mod.transform_polynomial_constraints(
                  sPtr, sDt, sShape, dPtr, dDt, dShape, order, wArr !== null, wPtr, wDt, wShape,
                ),
              ),
            ),
          ),
        );
        if (eq.size === 0) return 'Polynomial constraints estimation failed';
        const rows = eq.shape[0];
        const cols = eq.shape[1];
        const { S, Vt } = svd(eq.data as Float64Array, rows, cols);
        const lastRow = Vt.subarray((cols - 1) * cols, cols * cols);
        const checkIdx = rows < cols ? S.length - 1 : S.length - 2;
        if (S[checkIdx] <= S[0] * 1e-10 || Math.abs(lastRow[cols - 1]) <= 1e-10) {
          return 'Degenerate polynomial fit';
        }
        const terms = (order + 1) * (order + 2) / 2;
        const coeffs = new Float64Array(2 * terms);
        for (let i = 0; i < 2 * terms; ++i) {
          coeffs[i] = -lastRow[i] / lastRow[cols - 1];
        }
        this.params = new NDArray(coeffs, [2, terms], 'float64');
        return null;
      } catch (err) {
        return translateWasmError(mod, err).message;
      }
    }

    estimate(src: ArrayLikeInput, dst: ArrayLikeInput, order = 2, weights: ArrayLikeInput | null = null): boolean {
      return this._estimate(src, dst, order, weights) === null;
    }

    static identity(dimensionality: number | null = null): PolynomialTransform {
      return new PolynomialTransform(null, { dimensionality });
    }

    static from_estimate(src: ArrayLikeInput, dst: ArrayLikeInput, order = 2, weights: ArrayLikeInput | null = null): PolynomialTransform | FailedEstimation {
      const tf = new PolynomialTransform();
      const msg = tf._estimate(src, dst, order, weights);
      return msg === null ? tf : new FailedEstimation(`PolynomialTransform: ${msg}`);
    }
  }

  class PiecewiseAffineTransform {
    affines: AffineTransform[] | null = null;
    inverse_affines: AffineTransform[] | null = null;
    _simplices: NDArray | null = null;
    _triangles: NDArray | null = null;
    _matrices: NDArray | null = null;
    _invSimplices: NDArray | null = null;
    _invTriangles: NDArray | null = null;
    _invMatrices: NDArray | null = null;

    constructor() {
      const selfCallable = ((coords: ArrayLikeInput) => selfCallable.__call__(coords)) as any;
      Object.setPrototypeOf(selfCallable, new.target.prototype);
      return selfCallable;
    }

    static identity(): PiecewiseAffineTransform {
      return new PiecewiseAffineTransform();
    }

    get inverse(): PiecewiseAffineTransform {
      const inv = new PiecewiseAffineTransform();
      inv.affines = this.inverse_affines ? [...this.inverse_affines] : null;
      inv.inverse_affines = this.affines ? [...this.affines] : null;
      inv._simplices = this._invSimplices;
      inv._triangles = this._invTriangles;
      inv._matrices = this._invMatrices;
      inv._invSimplices = this._simplices;
      inv._invTriangles = this._triangles;
      inv._invMatrices = this._matrices;
      return inv;
    }

    _estimate(src: ArrayLikeInput, dst: ArrayLikeInput): string | null {
      const s = toF64Coords(src);
      const d = toF64Coords(dst);
      try {
        const fwd = withInputBuffer(mod, s, (sP, sDt, sSh) =>
          withInputBuffer(mod, d, (dP, dDt, dSh) =>
            readOutputArrayList(mod, mod.transform_piecewise_affine_fit(sP, sDt, sSh, dP, dDt, dSh)),
          ),
        );
        const bwd = withInputBuffer(mod, d, (dP, dDt, dSh) =>
          withInputBuffer(mod, s, (sP, sDt, sSh) =>
            readOutputArrayList(mod, mod.transform_piecewise_affine_fit(dP, dDt, dSh, sP, sDt, sSh)),
          ),
        );
        if (fwd.length !== 3 || bwd.length !== 3) {
          return 'Degenerate control points for Delaunay triangulation';
        }
        this._simplices = fwd[0];
        this._triangles = fwd[1];
        this._matrices = fwd[2];
        this._invSimplices = bwd[0];
        this._invTriangles = bwd[1];
        this._invMatrices = bwd[2];

        const makeAffines = (mats: NDArray): AffineTransform[] => {
          const list: AffineTransform[] = [];
          const raw = mats.data as Float64Array;
          for (let i = 0; i < mats.shape[0]; ++i) {
            list.push(new AffineTransform(new NDArray(raw.subarray(i * 9, (i + 1) * 9).slice(), [3, 3], 'float64')));
          }
          return list;
        };
        this.affines = makeAffines(this._matrices);
        this.inverse_affines = makeAffines(this._invMatrices);
        return null;
      } catch (err) {
        return translateWasmError(mod, err).message;
      }
    }

    estimate(src: ArrayLikeInput, dst: ArrayLikeInput): boolean {
      return this._estimate(src, dst) === null;
    }

    static from_estimate(src: ArrayLikeInput, dst: ArrayLikeInput): PiecewiseAffineTransform | FailedEstimation {
      const tf = new PiecewiseAffineTransform();
      const msg = tf._estimate(src, dst);
      return msg === null ? tf : new FailedEstimation(`PiecewiseAffineTransform: ${msg}`);
    }

    __call__(coords: ArrayLikeInput): NDArray {
      if (!this._triangles || !this._matrices) {
        throw new Error('PiecewiseAffineTransform has not been estimated');
      }
      const pts = toF64Coords(coords);
      try {
        return withInputBuffer(mod, this._triangles, (tP, tDt, tSh) =>
          withInputBuffer(mod, this._matrices!, (mP, mDt, mSh) =>
            withInputBuffer(mod, pts, (cP, cDt, cSh) =>
              readOutputArray(mod, mod.transform_piecewise_affine_apply(tP, tDt, tSh, mP, mDt, mSh, cP, cDt, cSh)),
            ),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    residuals(src: ArrayLikeInput, dst: ArrayLikeInput): NDArray {
      const pred = this.__call__(src);
      return euclideanResiduals2D(pred, toF64Coords(dst));
    }
  }

  class ThinPlateSplineTransform {
    src: NDArray | null = null;
    _weights: NDArray | null = null;

    constructor() {
      const selfCallable = ((coords: ArrayLikeInput) => selfCallable.__call__(coords)) as any;
      Object.setPrototypeOf(selfCallable, new.target.prototype);
      return selfCallable;
    }

    get inverse(): never {
      throw new Error('ThinPlateSplineTransform does not support inverse');
    }

    _estimate(src: ArrayLikeInput, dst: ArrayLikeInput): string | null {
      const s = toF64Coords(src);
      const d = toF64Coords(dst);
      if (s.size === 0 || d.size === 0) throw new Error('The parameter cannot be an empty array');
      if (s.shape[0] < 3 || d.shape[0] < 3) throw new Error('Need at least 3 points in `src` and `dst`');
      if (s.shape[0] !== d.shape[0] || s.shape[1] !== 2 || d.shape[1] !== 2) {
        throw new Error('Shape of `src` and `dst` must match (N, 2)');
      }
      try {
        const w = withInputBuffer(mod, s, (sP, sDt, sSh) =>
          withInputBuffer(mod, d, (dP, dDt, dSh) =>
            readOutputArray(mod, mod.transform_thin_plate_spline_fit(sP, sDt, sSh, dP, dDt, dSh)),
          ),
        );
        if (w.size === 0) return 'ThinPlateSplineTransform fit failed';
        this.src = s;
        this._weights = w;
        return null;
      } catch (err) {
        return translateWasmError(mod, err).message;
      }
    }

    estimate(src: ArrayLikeInput, dst: ArrayLikeInput): boolean {
      return this._estimate(src, dst) === null;
    }

    static from_estimate(src: ArrayLikeInput, dst: ArrayLikeInput): ThinPlateSplineTransform | FailedEstimation {
      const tf = new ThinPlateSplineTransform();
      const msg = tf._estimate(src, dst);
      return msg === null ? tf : new FailedEstimation(`ThinPlateSplineTransform: ${msg}`);
    }

    __call__(coords: ArrayLikeInput): NDArray {
      if (!this.src || !this._weights) {
        throw new Error('Transformation is undefined, call `estimate` first');
      }
      const pts = toF64Coords(coords);
      try {
        return withInputBuffer(mod, this.src, (sP, sDt, sSh) =>
          withInputBuffer(mod, this._weights!, (wP, wDt, wSh) =>
            withInputBuffer(mod, pts, (cP, cDt, cSh) =>
              readOutputArray(mod, mod.transform_thin_plate_spline_apply(sP, sDt, sSh, wP, wDt, wSh, cP, cDt, cSh)),
            ),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    residuals(src: ArrayLikeInput, dst: ArrayLikeInput): NDArray {
      const pred = this.__call__(src);
      return euclideanResiduals2D(pred, toF64Coords(dst));
    }
  }

  // ---------- 29 Transform Functions ----------

  const TRANSFORM_CLASSES: Record<string, any> = {
    affine: AffineTransform,
    euclidean: EuclideanTransform,
    projective: ProjectiveTransform,
    similarity: SimilarityTransform,
    essential: EssentialMatrixTransform,
    fundamental: FundamentalMatrixTransform,
    'piecewise-affine': PiecewiseAffineTransform,
    polynomial: PolynomialTransform,
    'thin-plate-spline': ThinPlateSplineTransform,
  };

  function estimate_transform(ttype: string, src: ArrayLikeInput, dst: ArrayLikeInput, ...args: any[]): any {
    const Model = TRANSFORM_CLASSES[ttype.toLowerCase()];
    if (!Model) {
      throw new Error(`the transformation type '${ttype}' is not implemented`);
    }
    return Model.from_estimate(src, dst, ...args);
  }

  function resize(image: ArrayLikeInput, output_shape: number[], options: ResizeOptions = {}): NDArray {
    const arr = asNDArray(image);
    const {
      order = null,
      mode = 'reflect',
      cval = 0,
      clip = true,
      preserve_range = false,
      anti_aliasing = null,
      anti_aliasing_sigma = null,
    } = options;
    let resolvedShape = output_shape;
    let workArr = arr;
    if (resolvedShape.length > workArr.ndim) {
      workArr = workArr.reshape(...workArr.shape, ...new Array<number>(resolvedShape.length - workArr.ndim).fill(1));
    } else if (resolvedShape.length === workArr.ndim - 1) {
      resolvedShape = [...resolvedShape, workArr.shape[workArr.ndim - 1]];
    } else if (resolvedShape.length < workArr.ndim) {
      throw new Error('output_shape length cannot be smaller than the image number of dimensions');
    }
    const resolvedOrder = resolveInterpolationOrder(workArr, order);
    const aa = anti_aliasing !== null && anti_aliasing !== undefined
      ? anti_aliasing
      : (workArr.dtype !== 'bool' &&
         !(['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64'].includes(workArr.dtype) && resolvedOrder === 0) &&
         resolvedShape.some((s, i) => s < workArr.shape[i]));

    return withVecDouble(resolvedShape, (outShapeVec) => {
      const sigmasVec = aa ? acquireVecDouble(workArr.ndim) : getEmptyVecDouble();
      try {
        if (aa) {
          for (let i = 0; i < workArr.ndim; ++i) {
            const factor = workArr.shape[i] / resolvedShape[i];
            let sigma: number;
            if (anti_aliasing_sigma === null || anti_aliasing_sigma === undefined) {
              sigma = Math.max(0.0, (factor - 1.0) / 2.0);
            } else if (typeof anti_aliasing_sigma === 'number') {
              sigma = anti_aliasing_sigma;
            } else {
              sigma = anti_aliasing_sigma[i] ?? 0.0;
            }
            sigmasVec.set(i, sigma);
          }
        }

        return withWasmInput(mod, workArr, (ptr, dt, shape) =>
          readOutputArray(
            mod,
            mod.transform_resize(
              ptr, dt, shape, outShapeVec, resolvedOrder, mode, cval, clip, preserve_range, aa, sigmasVec,
            ),
          ),
        );
      } finally {
        if (aa) {
          releaseVecDouble(sigmasVec);
        }
      }
    });
  }

  function rescale(image: ArrayLikeInput, scale: number | number[], options: RescaleOptions = {}): NDArray {
    const {
      order = null,
      mode = 'reflect',
      cval = 0,
      clip = true,
      preserve_range = false,
      anti_aliasing = null,
      anti_aliasing_sigma = null,
      channel_axis = null,
    } = options;
    let arr = asNDArray(image);
    let restoreAxis: number | null = null;
    if (channel_axis !== null && channel_axis !== undefined) {
      const ax = channel_axis < 0 ? arr.ndim + channel_axis : channel_axis;
      if (ax !== arr.ndim - 1) {
        restoreAxis = ax;
        arr = arr.moveaxis(ax, -1);
      }
    }
    const multichannel = channel_axis !== null && channel_axis !== undefined;
    let scales = Array.isArray(scale) ? [...scale] : new Array<number>(multichannel ? arr.ndim - 1 : arr.ndim).fill(scale);
    if (multichannel) scales = [...scales, 1];
    if (scales.length !== arr.ndim) {
      throw new Error('Supply a single scale, or one value per spatial axis');
    }
    const target = arr.shape.map((s, i) => Math.max(Math.round(scales[i] * s), 1));
    if (multichannel) target[target.length - 1] = arr.shape[arr.ndim - 1];
    let res = resize(arr, target, { order, mode, cval, clip, preserve_range, anti_aliasing, anti_aliasing_sigma });
    if (restoreAxis !== null) {
      res = res.moveaxis(-1, restoreAxis);
    }
    return res;
  }

  function resize_local_mean(
    image: ArrayLikeInput,
    output_shape: number[],
    options: { grid_mode?: boolean; preserve_range?: boolean; channel_axis?: number | null } = {},
  ): NDArray {
    const { grid_mode = true, preserve_range = false, channel_axis = null } = options;
    let arr = asNDArray(image);
    let restoreAxis: number | null = null;
    let resolvedShape = [...output_shape];
    if (channel_axis !== null && channel_axis !== undefined) {
      const ax = channel_axis < 0 ? arr.ndim + channel_axis : channel_axis;
      if (ax !== arr.ndim - 1) {
        restoreAxis = ax;
        arr = arr.moveaxis(ax, -1);
      }
      if (resolvedShape.length === arr.ndim - 1) {
        resolvedShape = [...resolvedShape, arr.shape[arr.ndim - 1]];
      }
    } else if (resolvedShape.length === arr.ndim - 1) {
      resolvedShape = [...resolvedShape, arr.shape[arr.ndim - 1]];
    }
    return withVecDouble(resolvedShape, (vec) => {
      try {
        let res = withInputBuffer(mod, arr, (ptr, dt, shape) =>
          readOutputArray(
            mod,
            mod.transform_resize_local_mean(ptr, dt, shape, vec, grid_mode, preserve_range),
          ),
        );
        if (restoreAxis !== null) res = res.moveaxis(-1, restoreAxis);
        return res;
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    });
  }

  function downscale_local_mean(
    image: ArrayLikeInput,
    factors: number | number[],
    options: { cval?: number; clip?: boolean } | number = {},
    clip = true,
  ): NDArray {
    let cval = 0;
    if (typeof options === 'number') {
      cval = options;
      void clip;
    } else {
      cval = options.cval ?? 0;
    }
    const arr = asNDArray(image);
    const fac = typeof factors === 'number' ? new Array<number>(arr.ndim).fill(factors) : factors;
    return withVecDouble(fac, (vec) => {
      return withWasmInput(mod, arr, (ptr, dt, shape) =>
        readOutputArray(mod, mod.transform_downscale_local_mean(ptr, dt, shape, vec, cval)),
      );
    });
  }

  function smoothGaussian(arr: NDArray, sigma: number, mode: string, cval: number, channelAxis: number | null, preserveRange: boolean): NDArray {
    const sigmas = new Array<number>(arr.ndim).fill(sigma);
    if (channelAxis !== null) {
      const ax = channelAxis < 0 ? arr.ndim + channelAxis : channelAxis;
      sigmas[ax] = 0.0;
    }
    return withVecDouble(sigmas, (vec) => {
      return withWasmInput(mod, arr, (ptr, dt, shape) =>
        readOutputArray(mod, mod.transform_gaussian_smooth(ptr, dt, shape, vec, mode, cval, preserveRange)),
      );
    });
  }

  function pyramid_reduce(image: ArrayLikeInput, options: PyramidOptions = {}): NDArray {
    const {
      downscale = 2,
      sigma = null,
      order = 1,
      mode = 'reflect',
      cval = 0,
      preserve_range = false,
      channel_axis = null,
    } = options;
    const arr = asNDArray(image);
    const ax = channel_axis === null || channel_axis === undefined ? null : (channel_axis < 0 ? arr.ndim + channel_axis : channel_axis);
    const outShape = arr.shape.map((d, i) => (i === ax ? d : Math.ceil(d / downscale)));
    const effSigma = sigma ?? (2.0 * downscale) / 6.0;
    const smoothed = smoothGaussian(arr, effSigma, mode, cval, ax, preserve_range);
    return resize(smoothed, outShape, { order, mode, cval, clip: true, preserve_range: true, anti_aliasing: false });
  }

  function pyramid_expand(image: ArrayLikeInput, options: PyramidOptions = {}): NDArray {
    const {
      upscale = 2,
      sigma = null,
      order = 1,
      mode = 'reflect',
      cval = 0,
      preserve_range = false,
      channel_axis = null,
    } = options;
    const arr = asNDArray(image);
    const ax = channel_axis === null || channel_axis === undefined ? null : (channel_axis < 0 ? arr.ndim + channel_axis : channel_axis);
    const outShape = arr.shape.map((d, i) => (i === ax ? d : Math.ceil(d * upscale)));
    const effSigma = sigma ?? (2.0 * upscale) / 6.0;
    const resized = resize(arr, outShape, { order, mode, cval, clip: true, preserve_range, anti_aliasing: false });
    return smoothGaussian(resized, effSigma, mode, cval, ax, true);
  }

  function* pyramid_gaussian(image: ArrayLikeInput, options: PyramidOptions = {}): Generator<NDArray, void, unknown> {
    const {
      max_layer = -1,
      downscale = 2,
      sigma = null,
      order = 1,
      mode = 'reflect',
      cval = 0,
      preserve_range = false,
      channel_axis = null,
    } = options;
    const arr = asNDArray(image);
    let current = preserve_range || arr.dtype === 'float32' || arr.dtype === 'float64'
      ? arr.copy()
      : smoothGaussian(arr, 0.0, mode, cval, null, false);
    let layer = 0;
    yield current;
    while (layer !== max_layer) {
      layer += 1;
      const next = pyramid_reduce(current, { downscale, sigma, order, mode, cval, preserve_range: true, channel_axis });
      if (next.shape.every((d, i) => d === current.shape[i])) break;
      current = next;
      yield current;
    }
  }

  function* pyramid_laplacian(image: ArrayLikeInput, options: PyramidOptions = {}): Generator<NDArray, void, unknown> {
    const {
      max_layer = -1,
      downscale = 2,
      sigma = null,
      order = 1,
      mode = 'reflect',
      cval = 0,
      preserve_range = false,
      channel_axis = null,
    } = options;
    const arr = asNDArray(image);
    const ax = channel_axis === null || channel_axis === undefined ? null : (channel_axis < 0 ? arr.ndim + channel_axis : channel_axis);
    let current = preserve_range || arr.dtype === 'float32' || arr.dtype === 'float64'
      ? arr.copy()
      : smoothGaussian(arr, 0.0, mode, cval, null, false);
    const effSigma = sigma ?? (2.0 * downscale) / 6.0;
    let smoothed = smoothGaussian(current, effSigma, mode, cval, ax, true);
    const diff = (a: NDArray, b: NDArray): NDArray => {
      const out = allocTypedArray(a.dtype === 'float32' ? 'float32' : 'float64', a.size);
      for (let i = 0; i < a.size; ++i) (out as any)[i] = Number((a.data as any)[i]) - Number((b.data as any)[i]);
      return new NDArray(out, a.shape, a.dtype === 'float32' ? 'float32' : 'float64');
    };
    yield diff(current, smoothed);

    let layers = max_layer;
    if (layers === -1) {
      const maxDim = Math.max(...current.shape.filter((_, i) => i !== ax));
      layers = Math.ceil(Math.log(maxDim) / Math.log(downscale));
    }
    for (let l = 0; l < layers; ++l) {
      const reduced = current.shape.map((d, i) => (i === ax ? d : Math.ceil(d / downscale)));
      current = resize(smoothed, reduced, { order, mode, cval, clip: true, preserve_range: true, anti_aliasing: false });
      smoothed = smoothGaussian(current, effSigma, mode, cval, ax, true);
      yield diff(current, smoothed);
    }
  }

  function warpMapCoords(
    img: NDArray, coordArr: NDArray, resolvedOrder: number, mode: string,
    cval: number, clip: boolean, preserve_range: boolean,
  ): NDArray {
    try {
      return withInputBuffer(mod, img, (iPtr, iDt, iShape) =>
        withInputBuffer(mod, coordArr, (cPtr, cDt, cShape) =>
          readOutputArray(
            mod,
            mod.transform_warp_map_coords(
              iPtr, iDt, iShape, cPtr, cDt, cShape,
              resolvedOrder, mode, cval, clip, preserve_range,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function warp(image: ArrayLikeInput, inverse_map: any, options: WarpOptions = {}): NDArray {
    const {
      map_args = null,
      output_shape = null,
      order = null,
      mode = 'constant',
      cval = 0.0,
      clip = true,
      preserve_range = false,
    } = options;

    const img = asNDArray(image);
    const outShape = output_shape
      ? [...output_shape]
      : [img.shape[0], img.shape[1]];
    const outRows = outShape[0];
    const outCols = outShape[1];
    const resolvedOrder = resolveInterpolationOrder(img, order);

    // 1. Check if inverse_map is a 3x3 matrix or 3x3 matrix transform
    let matrixParams: number[] | null = null;
    if (inverse_map && inverse_map.params instanceof NDArray &&
        inverse_map.params.ndim === 2 && inverse_map.params.shape[0] === 3 && inverse_map.params.shape[1] === 3) {
      matrixParams = Array.from(inverse_map.params.data as Float64Array);
    } else if (
      inverse_map instanceof NDArray ||
      ArrayBuffer.isView(inverse_map) ||
      (Array.isArray(inverse_map) && inverse_map.length === 3 && Array.isArray(inverse_map[0]) && inverse_map[0].length === 3)
    ) {
      const mArr = asNDArray(inverse_map as any);
      if (mArr.ndim === 2 && mArr.shape[0] === 3 && mArr.shape[1] === 3) {
        matrixParams = Array.from(mArr.astype('float64').data as Float64Array);
      } else if (mArr.ndim >= 3 && mArr.shape[0] >= 2) {
        // 2. Coordinate array (ndim, H, W[, C])
        return warpMapCoords(img, mArr, resolvedOrder, mode, cval, clip, preserve_range);
      }
    }

    if (matrixParams !== null) {
      return withVecDouble(matrixParams, (pVec) => {
        return withWasmInput(mod, img, (ptr, dt, shape) =>
          readOutputArray(
            mod,
            mod.transform_warp_sample(
              ptr, dt, shape, outRows, outCols, 0, pVec,
              resolvedOrder, mode, cval, clip, preserve_range,
            ),
          ),
        );
      });
    }

    // 3. Callable transform (PolynomialTransform, PiecewiseAffineTransform, ThinPlateSplineTransform, or JS function)
    const callable = typeof inverse_map === 'function'
      ? inverse_map
      : isTransformLike(inverse_map) && typeof inverse_map.__call__ === 'function'
        ? (c: NDArray) => inverse_map.__call__(c)
        : null;
    if (!callable) {
      throw new Error('warp inverse_map must be a transform instance, 3x3 matrix, coordinate array, or callback function');
    }

    const n = outRows * outCols;
    const grid = new Float64Array(n * 2);
    for (let r = 0; r < outRows; ++r) {
      for (let c = 0; c < outCols; ++c) {
        const idx = r * outCols + c;
        grid[2 * idx] = c;
        grid[2 * idx + 1] = r;
      }
    }
    const gridArr = new NDArray(grid, [n, 2], 'float64');
    const mapped = map_args !== null && map_args !== undefined
      ? (Array.isArray(map_args) ? asNDArray(callable(gridArr, ...map_args)) : asNDArray(callable(gridArr, map_args)))
      : asNDArray(callable(gridArr));
    const mData = mapped.astype('float64').data as Float64Array;
    const coordBuf = new Float64Array(2 * n);
    for (let i = 0; i < n; ++i) {
      coordBuf[i] = mData[2 * i + 1];     // row
      coordBuf[n + i] = mData[2 * i];     // col
    }
    const coordArr = new NDArray(coordBuf, [2, outRows, outCols], 'float64');
    return warpMapCoords(img, coordArr, resolvedOrder, mode, cval, clip, preserve_range);
  }

  function warp_coords(coord_map: any, shape: number[], dtype: DTypeName = 'float64'): NDArray {
    if (dtype !== 'float32' && dtype !== 'float64') {
      throw new Error(`warp_coords dtype must be 'float32' or 'float64', got '${dtype}'`);
    }
    let matrixParams: number[] | null = null;
    if (coord_map && coord_map.params instanceof NDArray &&
        coord_map.params.ndim === 2 && coord_map.params.shape[0] === 3 && coord_map.params.shape[1] === 3) {
      matrixParams = Array.from(coord_map.params.data as Float64Array);
    } else if (coord_map instanceof NDArray || Array.isArray(coord_map)) {
      const m = asNDArray(coord_map);
      if (m.ndim === 2 && m.shape[0] === 3 && m.shape[1] === 3) {
        matrixParams = Array.from(m.astype('float64').data as Float64Array);
      }
    }
    if (matrixParams !== null) {
      return withVecDouble(shape, (shVec) =>
        withVecDouble(matrixParams!, (mVec) => {
          try {
            return readOutputArray(mod, mod.transform_warp_coords(shVec, mVec, dtype === 'float32'));
          } catch (err) {
            throw translateWasmError(mod, err);
          }
        }),
      );
    }
    const rows = shape[0];
    const cols = shape[1];
    const n = rows * cols;
    const grid = new Float64Array(n * 2);
    for (let r = 0; r < rows; ++r) {
      for (let c = 0; c < cols; ++c) {
        const idx = r * cols + c;
        grid[2 * idx] = c;
        grid[2 * idx + 1] = r;
      }
    }
    const mapped = asNDArray(coord_map(new NDArray(grid, [n, 2], 'float64'))).astype('float64').data as Float64Array;
    const color = shape.length === 3;
    const ch = color ? shape[2] : 1;
    const outShape = color ? [3, rows, cols, ch] : [2, rows, cols];
    const buf = allocTypedArray(dtype, (color ? 3 : 2) * n * ch);
    for (let i = 0; i < n; ++i) {
      for (let c = 0; c < ch; ++c) {
        const dstIdx = i * ch + c;
        (buf as any)[dstIdx] = mapped[2 * i + 1];
        (buf as any)[n * ch + dstIdx] = mapped[2 * i];
        if (color) (buf as any)[2 * n * ch + dstIdx] = c;
      }
    }
    return new NDArray(buf, outShape, dtype);
  }

  function rotate(image: ArrayLikeInput, angle: number, options: RotateOptions = {}): NDArray {
    const {
      resize: doResize = false,
      center = null,
      order = null,
      mode = 'constant',
      cval = 0,
      clip = true,
      preserve_range = false,
    } = options;
    const img = asNDArray(image);
    const rows = img.shape[0];
    const cols = img.shape[1];
    const cx = center ? center[0] : cols / 2.0 - 0.5;
    const cy = center ? center[1] : rows / 2.0 - 0.5;

    const rad = (angle * Math.PI) / 180.0;
    const cos = Math.cos(rad);
    const sin = Math.sin(rad);
    const rot = new Float64Array([cos, -sin, 0, sin, cos, 0, 0, 0, 1]);
    const tIn = new Float64Array([1, 0, cx, 0, 1, cy, 0, 0, 1]);
    const tOut = new Float64Array([1, 0, -cx, 0, 1, -cy, 0, 0, 1]);
    let mat = matMul(tIn, matMul(rot, tOut, 3, 3, 3), 3, 3, 3);
    let outRows = rows;
    let outCols = cols;
    if (doResize) {
      const invMat = matInv(mat, 3);
      const corners = [[0, 0], [0, rows - 1], [cols - 1, rows - 1], [cols - 1, 0]];
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (const [x, y] of corners) {
        const tx = invMat[0] * x + invMat[1] * y + invMat[2];
        const ty = invMat[3] * x + invMat[4] * y + invMat[5];
        if (tx < minX) minX = tx;
        if (tx > maxX) maxX = tx;
        if (ty < minY) minY = ty;
        if (ty > maxY) maxY = ty;
      }
      outCols = Math.round(maxX - minX + 1);
      outRows = Math.round(maxY - minY + 1);
      const trans = new Float64Array([1, 0, minX, 0, 1, minY, 0, 0, 1]);
      mat = matMul(mat, trans, 3, 3, 3);
    }
    mat[6] = 0; mat[7] = 0; mat[8] = 1;
    const resolvedOrder = resolveInterpolationOrder(img, order);
    return withVecDouble(mat, (pVec) => {
      return withWasmInput(mod, img, (ptr, dt, shape) =>
        readOutputArray(
          mod,
          mod.transform_warp_sample(
            ptr, dt, shape, outRows, outCols, 0, pVec,
            resolvedOrder, mode, cval, clip, preserve_range,
          ),
        ),
      );
    });
  }

  function swirl(image: ArrayLikeInput, options: SwirlOptions = {}): NDArray {
    const {
      center = null,
      strength = 1,
      radius = 100,
      rotation = 0,
      output_shape = null,
      order = null,
      mode = 'reflect',
      cval = 0,
      clip = true,
      preserve_range = false,
    } = options;
    const img = asNDArray(image);
    const rows = img.shape[0];
    const cols = img.shape[1];
    const cx = center ? center[0] : cols / 2.0;
    const cy = center ? center[1] : rows / 2.0;
    const outRows = output_shape ? Math.round(output_shape[0]) : rows;
    const outCols = output_shape ? Math.round(output_shape[1]) : cols;
    const decay = (radius / 5.0) * Math.LN2;
    const resolvedOrder = resolveInterpolationOrder(img, order);
    const pVec = acquireVecDouble(5);
    pVec.set(0, cx);
    pVec.set(1, cy);
    pVec.set(2, rotation);
    pVec.set(3, strength);
    pVec.set(4, decay);
    try {
      return withInputBuffer(mod, img, (ptr, dt, shape) =>
        readOutputArray(
          mod,
          mod.transform_warp_sample(
            ptr, dt, shape, outRows, outCols, 1, pVec,
            resolvedOrder, mode, cval, clip, preserve_range,
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      releaseVecDouble(pVec);
    }
  }

  function warp_polar(image: ArrayLikeInput, options: WarpPolarOptions = {}): NDArray {
    const {
      center = null,
      radius = null,
      output_shape = null,
      scaling = 'linear',
      channel_axis = null,
      order = null,
      mode = 'constant',
      cval = 0.0,
      clip = true,
      preserve_range = false,
    } = options;
    if (scaling !== 'linear' && scaling !== 'log') {
      throw new Error("Scaling value must be in {'linear', 'log'}");
    }
    let img = asNDArray(image);
    let restoreAxis: number | null = null;
    if (channel_axis !== null && channel_axis !== undefined) {
      const ax = channel_axis < 0 ? img.ndim + channel_axis : channel_axis;
      if (ax !== img.ndim - 1) {
        restoreAxis = ax;
        img = img.moveaxis(ax, -1);
      }
    }
    const rows = img.shape[0];
    const cols = img.shape[1];
    const cRow = center ? center[0] : rows / 2.0 - 0.5;
    const cCol = center ? center[1] : cols / 2.0 - 0.5;
    const rad = radius ?? Math.hypot(rows / 2.0, cols / 2.0);
    const outShape = output_shape ?? [360, Math.ceil(rad)];
    const outH = outShape[0];
    const outW = outShape[1];
    const divisor = scaling === 'linear' ? rad : Math.log(rad);
    const kAngle = outH / (2.0 * Math.PI);
    const kRadius = outW / divisor;
    const resolvedOrder = resolveInterpolationOrder(img, order);
    const pVec = acquireVecDouble(4);
    pVec.set(0, cCol);
    pVec.set(1, cRow);
    pVec.set(2, kAngle);
    pVec.set(3, kRadius);
    try {
      let out = withInputBuffer(mod, img, (ptr, dt, shape) =>
        readOutputArray(
          mod,
          mod.transform_warp_sample(
            ptr, dt, shape, outH, outW, scaling === 'linear' ? 2 : 3, pVec,
            resolvedOrder, mode, cval, clip, preserve_range,
          ),
        ),
      );
      if (restoreAxis !== null) out = out.moveaxis(-1, restoreAxis);
      return out;
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      releaseVecDouble(pVec);
    }
  }

  function integral_image(image: ArrayLikeInput, options: { dtype?: DTypeName | null } = {}): NDArray {
    const arr = asNDArray(image);
    if (arr.ndim === 0) return arr.copy();
    let targetDt: DTypeName = options.dtype ?? (
      arr.dtype === 'float32' || arr.dtype === 'float64' ? 'float64'
      : arr.dtype.startsWith('u') ? 'uint64'
      : 'int64'
    );
    const dtCode = targetDt === 'float32' ? 9
                 : targetDt === 'float64' ? 10
                 : targetDt === 'uint64' ? 7
                 : targetDt === 'int64' ? 8
                 : (() => { throw new Error(`Unsupported integral_image target dtype '${targetDt}'`); })();
    return withWasmInput(mod, arr, (ptr, dt, shape) =>
      readOutputArray(mod, mod.transform_integral_image(ptr, dt, shape, dtCode)),
    );
  }

  function integrate(ii: ArrayLikeInput, start: ArrayLikeInput, end: ArrayLikeInput): NDArray {
    const iiArr = asNDArray(ii);
    let stArr = asNDArray(start);
    let enArr = asNDArray(end);
    if (stArr.ndim === 1) stArr = stArr.reshape(1, stArr.shape[0]);
    if (enArr.ndim === 1) enArr = enArr.reshape(1, enArr.shape[0]);
    try {
      return withInputBuffer(mod, iiArr, (iiP, iiDt, iiSh) =>
        withInputBuffer(mod, stArr, (sP, sDt, sSh) =>
          withInputBuffer(mod, enArr, (eP, eDt, eSh) =>
            readOutputArray(mod, mod.transform_integrate(iiP, iiDt, iiSh, sP, sDt, sSh, eP, eDt, eSh)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function frt2(a: ArrayLikeInput): NDArray {
    const arr = asNDArray(a);
    return withWasmInput(mod, arr, (ptr, dt, shape) =>
      readOutputArray(mod, mod.transform_frt2(ptr, dt, shape)),
    );
  }

  function ifrt2(a: ArrayLikeInput): NDArray {
    const arr = asNDArray(a);
    if (arr.dtype !== 'bool' && !arr.dtype.startsWith('u')) {
      throw new Error('ifrt2 requires bool or unsigned integer input');
    }
    return withWasmInput(mod, arr, (ptr, dt, shape) =>
      readOutputArray(mod, mod.transform_ifrt2(ptr, dt, shape)),
    );
  }

  function* order_angles_golden_ratio(theta: ArrayLikeInput): Generator<number, void, unknown> {
    const arr = asNDArray(theta);
    let vec: any;
    try {
      vec = withInputBuffer(mod, arr, (ptr, dt, shape) =>
        mod.transform_order_angles_golden_ratio(ptr, dt, shape),
      );
      const out: number[] = [];
      try {
        for (let i = 0; i < vec.size(); ++i) out.push(vec.get(i));
      } finally {
        vec.delete();
      }
      for (const idx of out) yield idx;
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function fillAngleVec(theta: ArrayLikeInput | null | undefined, countFallback: number, defaultStep = 1.0): any {
    const arr = theta === null || theta === undefined ? null : asNDArray(theta);
    const len = arr === null ? countFallback : arr.size;
    const vec = acquireVecDouble(len);
    try {
      if (arr === null) {
        for (let i = 0; i < len; ++i) vec.set(i, i * defaultStep);
      } else {
        const src = arr.data as any;
        for (let i = 0; i < len; ++i) vec.set(i, Number(src[i]));
      }
      return vec;
    } catch (err) {
      releaseVecDouble(vec);
      throw err;
    }
  }

  function radon(
    image: ArrayLikeInput,
    options: { theta?: ArrayLikeInput | null; circle?: boolean; preserve_range?: boolean } = {},
  ): NDArray {
    const { theta = null, circle = true, preserve_range = false } = options;
    const useDefaultTheta = theta === null || theta === undefined;
    const tVec = useDefaultTheta ? getDefaultRadonThetaVec() : fillAngleVec(theta, 180, 1.0);
    try {
      return withInputBuffer(mod, image, (ptr, dt, shape) => {
        const res = mod.transform_radon(ptr, dt, shape, tVec, circle, preserve_range);
        try {
          return readOutputArray(mod, res.sinogram);
        } finally {
          res.delete();
        }
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      if (!useDefaultTheta) {
        releaseVecDouble(tVec);
      }
    }
  }

  function iradon(
    radon_image: ArrayLikeInput,
    options: {
      theta?: ArrayLikeInput | null;
      output_size?: number | null;
      filter_name?: string | null;
      interpolation?: string;
      circle?: boolean;
      preserve_range?: boolean;
    } = {},
  ): NDArray {
    const {
      theta = null,
      output_size = null,
      filter_name = 'ramp',
      interpolation = 'linear',
      circle = true,
      preserve_range = true,
    } = options;
    const filters: Record<string, number> = { ramp: 0, 'shepp-logan': 1, cosine: 2, hamming: 3, hann: 4 };
    const interps: Record<string, number> = { linear: 0, nearest: 1, cubic: 2 };
    const fIdx = filter_name === null || filter_name === undefined ? 5 : filters[filter_name];
    if (fIdx === undefined) throw new Error(`Unknown filter: ${filter_name}`);
    const iIdx = interps[interpolation];
    if (iIdx === undefined) throw new Error(`Unknown interpolation: ${interpolation}`);

    const arr = asNDArray(radon_image);
    const count = arr.shape[1];
    const tVec = fillAngleVec(theta, count, 180.0 / count);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, shape) =>
        readOutputArray(
          mod,
          mod.transform_iradon(ptr, dt, shape, tVec, output_size ?? -1, fIdx, iIdx, circle, preserve_range),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      releaseVecDouble(tVec);
    }
  }

  function iradon_sart(
    radon_image: ArrayLikeInput,
    options: {
      theta?: ArrayLikeInput | null;
      image?: ArrayLikeInput | null;
      projection_shifts?: ArrayLikeInput | null;
      clip?: [number, number] | null;
      relaxation?: number;
      dtype?: DTypeName | null;
    } = {},
  ): NDArray {
    const {
      theta = null,
      image = null,
      projection_shifts = null,
      clip = null,
      relaxation = 0.15,
      dtype = null,
    } = options;
    const sino = asNDArray(radon_image);
    const count = sino.shape[1];
    const targetDt = dtype ?? (sino.dtype === 'float32' ? 'float32' : 'float64');
    if (targetDt !== 'float32' && targetDt !== 'float64') {
      throw new Error(`Unsupported iradon_sart dtype '${targetDt}'`);
    }

    const tVec = fillAngleVec(theta, count, 180.0 / count);
    let sVec: any;
    try {
      sVec = acquireVecDouble(count);
    } catch (err) {
      releaseVecDouble(tVec);
      throw err;
    }
    if (projection_shifts !== null && projection_shifts !== undefined) {
      const sArr = asNDArray(projection_shifts);
      const sSrc = sArr.data as any;
      for (let i = 0; i < count; ++i) sVec.set(i, Number(sSrc[i]));
    } else {
      for (let i = 0; i < count; ++i) sVec.set(i, 0);
    }
    try {
      return withInputBuffer(mod, sino, (sPtr, sDt, sShape) =>
        withOptionalInputBuffer(mod, image, (iPtr, iDt, iShape, iArr) =>
          readOutputArray(
            mod,
            mod.transform_iradon_sart(
              sPtr, sDt, sShape, tVec,
              iArr !== null, iPtr, iDt, iShape,
              sVec,
              clip !== null && clip !== undefined,
              clip ? clip[0] : 0.0,
              clip ? clip[1] : 0.0,
              relaxation,
              targetDt === 'float32',
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      releaseVecDouble(tVec);
      releaseVecDouble(sVec);
    }
  }

  function hough_circle(
    image: ArrayLikeInput,
    radius: number | ArrayLikeInput,
    options: { normalize?: boolean; full_output?: boolean } = {},
  ): NDArray {
    const { normalize = true, full_output = false } = options;
    const radii = typeof radius === 'number'
      ? [radius]
      : Array.from(asNDArray(radius).astype('int32').data as Int32Array);
    const rVec = toVecInt(mod, radii);
    try {
      return withInputBuffer(mod, image, (ptr, dt, shape) =>
        readOutputArray(mod, mod.transform_hough_circle(ptr, dt, shape, rVec, normalize, full_output)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      rVec.delete();
    }
  }

  function hough_circle_peaks(
    hspaces: ArrayLikeInput,
    radii: ArrayLikeInput,
    options: {
      min_xdistance?: number;
      min_ydistance?: number;
      threshold?: number | null;
      num_peaks?: number;
      total_num_peaks?: number;
      normalize?: boolean;
    } = {},
  ): [NDArray, NDArray, NDArray, NDArray] {
    const {
      min_xdistance = 1,
      min_ydistance = 1,
      threshold = null,
      num_peaks = Infinity,
      total_num_peaks = Infinity,
      normalize = false,
    } = options;
    const rArr = Array.from(asNDArray(radii).astype('int32').data as Int32Array);
    const rVec = toVecInt(mod, rArr);
    const hasNumPeaks = Number.isFinite(num_peaks);
    const hasTotalPeaks = Number.isFinite(total_num_peaks);
    try {
      const out = withInputBuffer(mod, hspaces, (ptr, dt, shape) =>
        readOutputArrayList(
          mod,
          mod.transform_hough_circle_peaks(
            ptr, dt, shape, rVec, min_xdistance, min_ydistance,
            threshold !== null && threshold !== undefined, threshold ?? 0.0,
            hasNumPeaks, hasNumPeaks ? num_peaks : 0,
            hasTotalPeaks, hasTotalPeaks ? total_num_peaks : 0,
            normalize,
          ),
        ),
      );
      return [out[0], out[1], out[2], out[3]];
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      rVec.delete();
    }
  }

  function hough_ellipse(
    image: ArrayLikeInput,
    options: { threshold?: number; accuracy?: number; min_size?: number; max_size?: number | null } = {},
  ): { accumulator: number; yc: number; xc: number; a: number; b: number; orientation: number }[] {
    const { threshold = 4, accuracy = 1, min_size = 4, max_size = null } = options;
    try {
      const arr = withInputBuffer(mod, image, (ptr, dt, shape) =>
        readOutputArray(
          mod,
          mod.transform_hough_ellipse(
            ptr, dt, shape, threshold, accuracy, min_size,
            max_size !== null && max_size !== undefined, max_size ?? 0,
          ),
        ),
      );
      const count = arr.shape[0];
      const d = arr.data as Float64Array;
      const results: { accumulator: number; yc: number; xc: number; a: number; b: number; orientation: number }[] = [];
      for (let i = 0; i < count; ++i) {
        results.push({
          accumulator: d[6 * i],
          yc: d[6 * i + 1],
          xc: d[6 * i + 2],
          a: d[6 * i + 3],
          b: d[6 * i + 4],
          orientation: d[6 * i + 5],
        });
      }
      return results;
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function hough_line(
    image: ArrayLikeInput,
    theta: ArrayLikeInput | null = null,
  ): [NDArray, NDArray, NDArray] {
    const hasTheta = theta !== null && theta !== undefined;
    const angles = hasTheta ? (asNDArray(theta).astype('float64').data as Float64Array) : [];
    const tVec = hasTheta ? null : getEmptyVecDouble();
    if (hasTheta) {
      return withVecDouble(angles, (tv) => {
        try {
          const out = withInputBuffer(mod, image, (ptr, dt, shape) =>
            readOutputArrayList(mod, mod.transform_hough_line(ptr, dt, shape, true, tv)),
          );
          return [out[0], out[1], out[2]];
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      });
    }
    try {
      const out = withInputBuffer(mod, image, (ptr, dt, shape) =>
        readOutputArrayList(mod, mod.transform_hough_line(ptr, dt, shape, false, tVec)),
      );
      return [out[0], out[1], out[2]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function hough_line_peaks(
    hspace: ArrayLikeInput,
    angles: ArrayLikeInput,
    dists: ArrayLikeInput,
    options: { min_distance?: number; min_angle?: number; threshold?: number | null; num_peaks?: number } = {},
  ): [NDArray, NDArray, NDArray] {
    const { min_distance = 9, min_angle = 10, threshold = null, num_peaks = Infinity } = options;
    const aArr = asNDArray(angles).astype('float64').data as Float64Array;
    const dArr = asNDArray(dists).astype('float64').data as Float64Array;
    const hasNumPeaks = Number.isFinite(num_peaks);
    return withVecDouble(aArr, (aVec) =>
      withVecDouble(dArr, (dVec) => {
        try {
          const out = withInputBuffer(mod, hspace, (ptr, dt, shape) =>
            readOutputArrayList(
              mod,
              mod.transform_hough_line_peaks(
                ptr, dt, shape, aVec, dVec, min_distance, min_angle,
                threshold !== null && threshold !== undefined, threshold ?? 0.0,
                hasNumPeaks, hasNumPeaks ? num_peaks : 0,
              ),
            ),
          );
          return [out[0], out[1], out[2]];
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function probabilistic_hough_line(
    image: ArrayLikeInput,
    options: {
      threshold?: number;
      line_length?: number;
      line_gap?: number;
      theta?: ArrayLikeInput | null;
      rng?: number | null;
    } = {},
  ): [[number, number], [number, number]][] {
    const {
      threshold = 10,
      line_length = 50,
      line_gap = 10,
      theta = null,
      rng = null,
    } = options;
    const hasTheta = theta !== null && theta !== undefined;
    const hasSeed = rng !== null && rng !== undefined;
    const run = (tVec: any): [[number, number], [number, number]][] => {
      try {
        const vec = withInputBuffer(mod, image, (ptr, dt, shape) =>
          mod.transform_probabilistic_hough_line(
            ptr, dt, shape, threshold, line_length, line_gap,
            hasTheta, tVec, hasSeed, rng ?? 0,
          ),
        );
        const segments: [[number, number], [number, number]][] = [];
        try {
          const n = vec.size();
          for (let i = 0; i < n; i += 4) {
            segments.push([
              [vec.get(i), vec.get(i + 1)],
              [vec.get(i + 2), vec.get(i + 3)],
            ]);
          }
        } finally {
          vec.delete();
        }
        return segments;
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    };
    if (!hasTheta) {
      return run(getEmptyVecDouble());
    }
    const angles = asNDArray(theta).astype('float64').data as Float64Array;
    return withVecDouble(angles, run);
  }

  function windowed_resample(
    image: ArrayLikeInput,
    output_shape: [number, number] | readonly number[],
    method: 'lanczos' | 'bicubic' | 'hamming' | 'box' | 'bilinear' | 'nearest' = 'lanczos',
    options: {
      reducing_gap?: number;
      premultiply_alpha?: boolean;
      crop?: [number, number, number, number] | null;
    } = {},
  ): NDArray {
    const arr = asNDArray(image);
    const [x0, y0, x1, y1] = options.crop ?? [0, 0, 0, 0];
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) => {
        const out = mod.exposed_windowed_resample(
          ptr,
          dt,
          sh,
          output_shape[0],
          output_shape[1],
          method,
          options.reducing_gap ?? 0,
          options.premultiply_alpha ?? true,
          x0,
          y0,
          x1,
          y1,
        );
        try {
          return readOutputArray(mod, out);
        } finally {
          out.delete?.();
        }
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function spline_filter(
    image: ArrayLikeInput,
    order = 3,
    mode: 'mirror' | 'reflect' | 'nearest' | 'wrap' = 'mirror',
  ): NDArray {
    const arr = asNDArray(image);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) => {
        return readOutputArray(mod, mod.exposed_spline_filter(ptr, dt, sh, order, mode));
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function map_coordinates(
    input: ArrayLikeInput,
    coordinates: ArrayLikeInput,
    output: NDArray | null = null,
    order = 3,
    mode = 'constant',
    cval = 0.0,
    prefilter = true,
  ): NDArray {
    const arr = asNDArray(input);
    const coords = asNDArray(coordinates);
    try {
      return withInputBuffer(mod, arr, (iPtr, iDt, iSh) =>
        withInputBuffer(mod, coords, (cPtr, cDt, cSh) =>
          readOutputArray(
            mod,
            mod.transform_map_coordinates(iPtr, iDt, iSh, cPtr, cDt, cSh, order, mode, cval, prefilter),
            output ?? undefined,
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function remap(
    image: ArrayLikeInput,
    map_y: ArrayLikeInput,
    map_x: ArrayLikeInput,
    order: number | 'nearest' | 'bilinear' | 'bicubic' | 'lanczos' = 1,
    mode = 'constant',
    cval = 0.0,
    prefilter = true,
  ): NDArray {
    const orderMap: Record<string, number> = {
      nearest: 0,
      linear: 1,
      bilinear: 1,
      quadratic: 2,
      cubic: 3,
      bicubic: 3,
      quartic: 4,
      quintic: 5,
      lanczos: 6,
    };
    const ord = typeof order === 'string' ? (orderMap[order.toLowerCase()] ?? 1) : order;
    const arr = asNDArray(image);
    const my = asNDArray(map_y);
    const mx = asNDArray(map_x);
    try {
      return withInputBuffer(mod, arr, (iPtr, iDt, iSh) =>
        withInputBuffer(mod, my, (myPtr, myDt, mySh) =>
          withInputBuffer(mod, mx, (mxPtr, mxDt, mxSh) =>
            readOutputArray(
              mod,
              mod.transform_remap(iPtr, iDt, iSh, myPtr, myDt, mySh, mxPtr, mxDt, mxSh, ord, mode, cval, prefilter),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function pyramid_collapse(
    laplacian_pyramid: readonly ArrayLikeInput[],
  ): NDArray {
    if (!Array.isArray(laplacian_pyramid) || laplacian_pyramid.length === 0) {
      throw new Error('laplacian_pyramid must not be empty');
    }
    const levels = laplacian_pyramid.map((lv) => asNDArray(lv));
    const ndim0 = levels[0].ndim;
    if (ndim0 !== 2 && ndim0 !== 3) {
      throw new Error('pyramid levels must be 2D (H, W) or 3D (H, W, C)');
    }
    const channels = ndim0 === 3 ? levels[0].shape[2] : 1;
    let allF32 = true;
    for (const lv of levels) {
      if (lv.ndim !== ndim0) {
        throw new Error('all pyramid levels must share the same rank and channel count');
      }
      const ch = ndim0 === 3 ? lv.shape[2] : 1;
      if (ch !== channels || lv.shape[0] <= 0 || lv.shape[1] <= 0 || ch <= 0) {
        throw new Error('all pyramid levels must have positive dimensions and matching channel count');
      }
      if (lv.dtype !== 'float32') {
        allF32 = false;
      }
    }

    const ptrs: number[] = [];
    const dtypes: number[] = [];
    const heights: number[] = [];
    const widths: number[] = [];

    const runWithLevels = (idx: number): NDArray => {
      if (idx === levels.length) {
        return withVecDouble(ptrs, (pVec) =>
          withVecDouble(heights, (hVec) =>
            withVecDouble(widths, (wVec) => {
              const dVec = toVecInt(mod, dtypes);
              try {
                return readOutputArray(
                  mod,
                  mod.transform_pyramid_collapse(pVec, dVec, hVec, wVec, channels),
                );
              } finally {
                dVec.delete();
              }
            }),
          ),
        );
      }
      const lv = levels[idx];
      return withInputBuffer(mod, lv, (ptr, dt) => {
        ptrs.push(ptr);
        dtypes.push(dt);
        heights.push(lv.shape[0]);
        widths.push(lv.shape[1]);
        return runWithLevels(idx + 1);
      });
    };

    try {
      let out = runWithLevels(0);
      if (ndim0 === 3 && channels === 1) {
        out = out.reshape(levels[0].shape[0], levels[0].shape[1], 1);
      }
      if (allF32) {
        out = out.astype('float32');
      }
      return out;
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function runCylOrSphWarp(
    spherical: boolean,
    image: NDArrayInput,
    focal_length: number,
    options: CylindricalWarpOptions = {},
  ): NDArray {
    const {
      center = null,
      order = 'linear',
      mode = 'constant',
      cval = 0.0,
    } = options;
    let hasCenter = false;
    let cx = 0.0;
    let cy = 0.0;
    if (center !== null && center !== undefined) {
      if (center.length !== 2) {
        throw new Error('center must be a 2-element [cx, cy] sequence');
      }
      hasCenter = true;
      cx = Number(center[0]);
      cy = Number(center[1]);
    }
    const orderStr = String(order);
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          spherical
            ? mod.transform_spherical_warp(ptr, dt, sh, focal_length, hasCenter, cx, cy, orderStr, mode, cval)
            : mod.transform_cylindrical_warp(ptr, dt, sh, focal_length, hasCenter, cx, cy, orderStr, mode, cval),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function cylindrical_warp(
    image: NDArrayInput,
    focal_length: number,
    options: CylindricalWarpOptions = {},
  ): NDArray {
    return runCylOrSphWarp(false, image, focal_length, options);
  }

  function spherical_warp(
    image: NDArrayInput,
    focal_length: number,
    options: SphericalWarpOptions = {},
  ): NDArray {
    return runCylOrSphWarp(true, image, focal_length, options);
  }

  function stackPanoramaImages(images: NDArrayInput | readonly NDArrayInput[]): NDArray | HeapNDArray {
    if (!Array.isArray(images)) {
      const single = images as NDArrayInput;
      return single instanceof HeapNDArray ? single : asNDArray(single);
    }
    if (images.length === 0) {
      throw new Error('stitch_panorama requires at least one image');
    }
    const frames = images.map((im) => asNDArray(im));
    const first = frames[0];
    if (first.ndim !== 2 && first.ndim !== 3) {
      throw new Error('stitch_panorama images must be 2D (H, W) or 3D (H, W, C)');
    }
    let allSameDtype = true;
    for (let i = 1; i < frames.length; ++i) {
      const f = frames[i];
      if (f.ndim !== first.ndim || f.shape.some((d, ax) => d !== first.shape[ax])) {
        throw new Error('stitch_panorama images must all have identical shapes');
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
    const stackedBuf = allocTypedArray(targetDType, frames.length * frameElems);
    for (let i = 0; i < frames.length; ++i) {
      const converted = frames[i].dtype === targetDType ? frames[i] : frames[i].astype(targetDType);
      (stackedBuf as any).set(converted.data as any, i * frameElems);
    }
    return new NDArray(stackedBuf, [frames.length, ...first.shape], targetDType);
  }

  function stitch_panorama(
    images: NDArrayInput | readonly NDArrayInput[],
    options: StitchPanoramaOptions = {},
  ): NDArray {
    const {
      focal_length = null,
      projection = 'cylindrical',
      blend_levels = 5,
      gain_comp = true,
      seam_method = 'graphcut',
    } = options;
    const stacked = stackPanoramaImages(images);
    const effFocal = focal_length !== null && focal_length !== undefined ? focal_length : 0.0;
    try {
      return withInputBuffer(mod, stacked, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.transform_stitch_panorama(
            ptr,
            dt,
            sh,
            effFocal,
            projection,
            blend_levels | 0,
            Boolean(gain_comp),
            seam_method,
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function tilted_integral_image(image: NDArrayInput): NDArray {
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(mod, mod.transform_tilted_integral_image(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function withOptionalVolumeShape<T>(
    volumeShape: [number, number, number] | readonly number[] | null | undefined,
    fn: (vec: any) => T,
  ): T {
    if (volumeShape === null || volumeShape === undefined) {
      return fn(getEmptyVecDouble());
    }
    return withVecDouble(volumeShape, fn);
  }

  function iradon_fdk(
    projections: NDArrayInput,
    angles: NDArrayInput,
    options: IradonFdkOptions = {},
  ): NDArray {
    const {
      dso = 200.0,
      dsd = 400.0,
      volume_shape = null,
      filter_name = 'ramp',
    } = options;
    const filterStr = filter_name === null ? 'none' : filter_name;
    try {
      return withInputBuffer(mod, projections, (pPtr, pDt, pSh) =>
        withInputBuffer(mod, angles, (aPtr, aDt, aSh) =>
          withOptionalVolumeShape(volume_shape, (volShVec) =>
            readOutputArray(
              mod,
              mod.transform_iradon_fdk(pPtr, pDt, pSh, aPtr, aDt, aSh, dso, dsd, volShVec, filterStr),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function iradon_cgls_3d(
    projections: NDArrayInput,
    angles: NDArrayInput,
    options: IradonCgls3dOptions = {},
  ): NDArray {
    const {
      dso = 200.0,
      dsd = 400.0,
      volume_shape = null,
      num_iter = 15,
      damping = 0.0,
    } = options;
    try {
      return withInputBuffer(mod, projections, (pPtr, pDt, pSh) =>
        withInputBuffer(mod, angles, (aPtr, aDt, aSh) =>
          withOptionalVolumeShape(volume_shape, (volShVec) =>
            readOutputArray(
              mod,
              mod.transform_iradon_cgls_3d(
                pPtr,
                pDt,
                pSh,
                aPtr,
                aDt,
                aSh,
                dso,
                dsd,
                volShVec,
                num_iter | 0,
                damping,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function isPlainTransformOptions(v: unknown): v is Record<string, any> {
    return isOptionsObject(v) && !(v instanceof HeapNDArray);
  }

  function estimate_skew_angle(
    image: NDArrayInput,
    maxAngleOrOpts: number | EstimateSkewAngleOptions = 45.0,
    coarse_step = 1.0,
    fine_step = 0.1,
  ): number {
    let max_angle = 45.0;
    let coarseStepVal = coarse_step;
    let fineStepVal = fine_step;
    if (isOptionsObject(maxAngleOrOpts)) {
      max_angle = maxAngleOrOpts.max_angle ?? 45.0;
      coarseStepVal = maxAngleOrOpts.coarse_step ?? coarse_step;
      fineStepVal = maxAngleOrOpts.fine_step ?? fine_step;
    } else {
      max_angle = maxAngleOrOpts;
    }
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        mod.transform_estimate_skew_angle(
          ptr,
          dt,
          sh,
          Number(max_angle),
          Number(coarseStepVal),
          Number(fineStepVal),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function deskew_document(
    image: NDArrayInput,
    angleOrOpts: number | null | DeskewDocumentOptions = null,
    max_angle = 45.0,
    border_mode = 'constant',
    cval = 255.0,
  ): NDArray {
    let angleVal: number | null = null;
    let maxAngleVal = max_angle;
    let borderModeVal = border_mode;
    let cvalVal = cval;
    if (isOptionsObject(angleOrOpts)) {
      angleVal = angleOrOpts.angle ?? null;
      maxAngleVal = angleOrOpts.max_angle ?? max_angle;
      borderModeVal = angleOrOpts.border_mode ?? border_mode;
      cvalVal = angleOrOpts.cval ?? cval;
    } else {
      angleVal = angleOrOpts;
    }
    const hasAngle = angleVal !== null && angleVal !== undefined;
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.transform_deskew_document(
            ptr,
            dt,
            sh,
            hasAngle,
            hasAngle ? Number(angleVal) : 0.0,
            Number(maxAngleVal),
            borderModeVal,
            Number(cvalVal),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function detect_document_quad(
    image: NDArrayInput,
    minAreaRatioOrOpts: number | DetectDocumentQuadOptions = 0.1,
  ): NDArray {
    const min_area_ratio = isOptionsObject(minAreaRatioOrOpts)
      ? (minAreaRatioOrOpts.min_area_ratio ?? 0.1)
      : minAreaRatioOrOpts;
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(mod, mod.transform_detect_document_quad(ptr, dt, sh, Number(min_area_ratio))),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function parseQuadOutputShape(
    outputShape: readonly number[] | NDArray | HeapNDArray | null | undefined,
  ): [number, number] {
    if (outputShape === null || outputShape === undefined) {
      return [0, 0];
    }
    if (outputShape instanceof NDArray || outputShape instanceof HeapNDArray) {
      const arr = outputShape instanceof HeapNDArray ? outputShape.toNDArray() : outputShape;
      if (arr.size !== 2) {
        throw new RangeError('output_shape must have length 2 [height, width]');
      }
      return [Math.trunc(Number(arr.data[0])), Math.trunc(Number(arr.data[1]))];
    }
    if (Array.isArray(outputShape) || ArrayBuffer.isView(outputShape)) {
      const len = (outputShape as ArrayLike<number>).length;
      if (len !== 2) {
        throw new RangeError('output_shape must have length 2 [height, width]');
      }
      return [
        Math.trunc(Number((outputShape as ArrayLike<number>)[0])),
        Math.trunc(Number((outputShape as ArrayLike<number>)[1])),
      ];
    }
    throw new TypeError('output_shape must be null or a 2-element [height, width] sequence');
  }

  function warp_document_quad(
    image: NDArrayInput,
    quad: NDArrayInput,
    outputShapeOrOpts: readonly number[] | NDArray | HeapNDArray | WarpDocumentQuadOptions | null = null,
    order: number | string = 1,
    border_mode = 'constant',
    cval = 0.0,
  ): NDArray {
    let outputShapeVal: readonly number[] | NDArray | HeapNDArray | null = null;
    let orderVal: number | string = order;
    let borderModeVal = border_mode;
    let cvalVal = cval;
    if (isPlainTransformOptions(outputShapeOrOpts)) {
      const opts = outputShapeOrOpts as WarpDocumentQuadOptions;
      outputShapeVal = opts.output_shape ?? null;
      orderVal = opts.order ?? order;
      borderModeVal = opts.border_mode ?? border_mode;
      cvalVal = opts.cval ?? cval;
    } else {
      outputShapeVal = outputShapeOrOpts;
    }
    const [outH, outW] = parseQuadOutputShape(outputShapeVal);
    try {
      return withInputBuffer(mod, image, (imgPtr, imgDt, imgSh) =>
        withInputBuffer(mod, quad, (qPtr, qDt, qSh) =>
          readOutputArray(
            mod,
            mod.transform_warp_document_quad(
              imgPtr,
              imgDt,
              imgSh,
              qPtr,
              qDt,
              qSh,
              outH,
              outW,
              String(orderVal),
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

  function encodeDocumentBaselines(
    baselines: readonly NDArrayInput[] | NDArray | HeapNDArray,
  ): { pts: NDArray; offsets: NDArray } {
    if (baselines instanceof NDArray || baselines instanceof HeapNDArray) {
      const arr = baselines instanceof HeapNDArray ? baselines.toNDArray() : baselines;
      if (arr.ndim !== 3 || arr.shape[2] !== 2) {
        throw new RangeError('baselines must be a sequence of (K_i, 2) point arrays');
      }
      const m = arr.shape[0];
      const k = arr.shape[1];
      if (m === 0) {
        throw new RangeError('baselines must not be empty when provided');
      }
      const f64 = arr.dtype === 'float64' ? arr : arr.astype('float64');
      const offs = new Int32Array(m + 1);
      for (let i = 0; i <= m; ++i) {
        offs[i] = i * k;
      }
      return {
        pts: new NDArray((f64.data as Float64Array).slice(), [m * k, 2], 'float64'),
        offsets: new NDArray(offs, [m + 1], 'int32'),
      };
    }
    if (!Array.isArray(baselines)) {
      throw new TypeError('baselines must be null or a sequence of (K_i, 2) point arrays');
    }
    if (baselines.length === 0) {
      throw new RangeError('baselines must not be empty when provided');
    }
    const curves = baselines.map((curve) => {
      const arr = asNDArray(curve);
      if (arr.ndim !== 2 || arr.shape[1] !== 2) {
        throw new RangeError('each baseline curve must have shape (K_i, 2)');
      }
      return arr.dtype === 'float64' ? arr : arr.astype('float64');
    });
    const m = curves.length;
    const offsets = new Int32Array(m + 1);
    let totalPts = 0;
    for (let i = 0; i < m; ++i) {
      offsets[i] = totalPts;
      totalPts += curves[i].shape[0];
    }
    offsets[m] = totalPts;
    const ptsData = new Float64Array(totalPts * 2);
    let cursor = 0;
    for (let i = 0; i < m; ++i) {
      ptsData.set(curves[i].data as Float64Array, cursor * 2);
      cursor += curves[i].shape[0];
    }
    return {
      pts: new NDArray(ptsData, [totalPts, 2], 'float64'),
      offsets: new NDArray(offsets, [m + 1], 'int32'),
    };
  }

  function dewarp_page(
    image: NDArrayInput,
    baselinesOrOpts: readonly NDArrayInput[] | NDArray | HeapNDArray | DewarpPageOptions | null = null,
    num_cols = 16,
    num_rows = 16,
    cval = 255.0,
  ): NDArray {
    let baselinesVal: readonly NDArrayInput[] | NDArray | HeapNDArray | null = null;
    let numColsVal = num_cols;
    let numRowsVal = num_rows;
    let cvalVal = cval;
    if (isPlainTransformOptions(baselinesOrOpts)) {
      const opts = baselinesOrOpts as DewarpPageOptions;
      baselinesVal = opts.baselines ?? null;
      numColsVal = opts.num_cols ?? num_cols;
      numRowsVal = opts.num_rows ?? num_rows;
      cvalVal = opts.cval ?? cval;
    } else {
      baselinesVal = baselinesOrOpts;
    }
    const encoded =
      baselinesVal !== null && baselinesVal !== undefined
        ? encodeDocumentBaselines(baselinesVal)
        : null;
    try {
      return withInputBuffer(mod, image, (imgPtr, imgDt, imgSh) =>
        withOptionalInputBuffer(mod, encoded ? encoded.pts : null, (ptsPtr, ptsDt, ptsSh, ptsArr) =>
          withOptionalInputBuffer(mod, encoded ? encoded.offsets : null, (offPtr, offDt, offSh) =>
            readOutputArray(
              mod,
              mod.transform_dewarp_page(
                imgPtr,
                imgDt,
                imgSh,
                ptsArr !== null,
                ptsPtr,
                ptsDt,
                ptsSh,
                offPtr,
                offDt,
                offSh,
                Math.trunc(numColsVal),
                Math.trunc(numRowsVal),
                Number(cvalVal),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function seam_carve(
    image: NDArrayInput,
    target_height: number,
    target_width: number,
    energyModeOrOpts: SeamEnergyMode | string | SeamCarveOptions = 'forward',
    protect_mask: NDArrayInput | null = null,
    remove_mask: NDArrayInput | null = null,
  ): NDArray {
    if (
      !Number.isFinite(target_height) ||
      !Number.isFinite(target_width) ||
      target_height <= 0 ||
      target_width <= 0
    ) {
      throw new RangeError('target_height and target_width must be positive');
    }
    let energyModeVal: SeamEnergyMode | string = 'forward';
    let protectMaskVal: NDArrayInput | null = protect_mask;
    let removeMaskVal: NDArrayInput | null = remove_mask;
    if (isPlainTransformOptions(energyModeOrOpts)) {
      const opts = energyModeOrOpts as SeamCarveOptions;
      energyModeVal = opts.energy_mode ?? 'forward';
      protectMaskVal = opts.protect_mask ?? null;
      removeMaskVal = opts.remove_mask ?? null;
    } else {
      energyModeVal = energyModeOrOpts;
    }
    try {
      return withInputBuffer(mod, image, (imgPtr, imgDt, imgSh) =>
        withOptionalInputBuffer(mod, protectMaskVal, (pPtr, pDt, pSh, pArr) =>
          withOptionalInputBuffer(mod, removeMaskVal, (rPtr, rDt, rSh, rArr) =>
            readOutputArray(
              mod,
              ext.transform_seam_carve(
                imgPtr,
                imgDt,
                imgSh,
                Math.trunc(target_height),
                Math.trunc(target_width),
                String(energyModeVal),
                pArr !== null,
                pPtr,
                pDt,
                pSh,
                rArr !== null,
                rPtr,
                rDt,
                rSh,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function warp_mls(
    image: NDArrayInput,
    src_pts: NDArrayInput,
    dst_pts: NDArrayInput,
    modeOrOpts: MlsMode | string | WarpMlsOptions = 'rigid',
    alpha = 1.0,
    grid_step = 4,
  ): NDArray {
    let modeVal: MlsMode | string = 'rigid';
    let alphaVal = alpha;
    let gridStepVal = grid_step;
    if (isPlainTransformOptions(modeOrOpts)) {
      const opts = modeOrOpts as WarpMlsOptions;
      modeVal = opts.mode ?? 'rigid';
      alphaVal = opts.alpha ?? alpha;
      gridStepVal = opts.grid_step ?? grid_step;
    } else {
      modeVal = modeOrOpts;
    }
    try {
      return withInputBuffer(mod, image, (imgPtr, imgDt, imgSh) =>
        withInputBuffer(mod, src_pts, (srcPtr, srcDt, srcSh) =>
          withInputBuffer(mod, dst_pts, (dstPtr, dstDt, dstSh) =>
            readOutputArray(
              mod,
              ext.transform_warp_mls(
                imgPtr,
                imgDt,
                imgSh,
                srcPtr,
                srcDt,
                srcSh,
                dstPtr,
                dstDt,
                dstSh,
                String(modeVal),
                Number(alphaVal),
                Math.trunc(gridStepVal),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function trace_contours_bezier(
    mask: NDArrayInput,
    turdsizeOrOpts: number | TraceContoursBezierOptions = 2,
    alphamax = 1.0,
    opttolerance = 0.2,
  ): NDArray[] {
    let turdsizeVal = 2;
    let alphamaxVal = alphamax;
    let opttoleranceVal = opttolerance;
    if (isPlainTransformOptions(turdsizeOrOpts)) {
      const opts = turdsizeOrOpts as TraceContoursBezierOptions;
      turdsizeVal = opts.turdsize ?? 2;
      alphamaxVal = opts.alphamax ?? alphamax;
      opttoleranceVal = opts.opttolerance ?? opttolerance;
    } else {
      turdsizeVal = turdsizeOrOpts;
    }
    if (!Number.isFinite(turdsizeVal) || turdsizeVal < 0) {
      throw new RangeError('turdsize must be non-negative');
    }
    try {
      const res = withInputBuffer(mod, mask, (ptr, dt, sh) =>
        ext.transform_trace_contours_bezier(
          ptr,
          dt,
          sh,
          Math.trunc(turdsizeVal),
          Number(alphamaxVal),
          Number(opttoleranceVal),
        ),
      );
      let cpArr: NDArray;
      let offArr: NDArray;
      try {
        cpArr = readOutputArray(mod, res.control_points);
      } catch (err) {
        try { res.offsets?.delete?.(); } catch {}
        try { res.is_hole?.delete?.(); } catch {}
        throw err;
      }
      try {
        offArr = readOutputArray(mod, res.offsets);
      } catch (err) {
        try { res.is_hole?.delete?.(); } catch {}
        throw err;
      }
      try {
        res.is_hole?.delete?.();
      } catch {}
      const cpData = cpArr.data as Float64Array;
      const offData = offArr.data as Int32Array;
      const k = Math.max(0, offData.length - 1);
      const contours: NDArray[] = new Array(k);
      for (let i = 0; i < k; ++i) {
        const start = offData[i];
        const end = offData[i + 1];
        const nSeg = end - start;
        contours[i] = new NDArray(cpData.slice(start * 8, end * 8), [nSeg, 4, 2], 'float64');
      }
      return contours;
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    AffineTransform,
    EssentialMatrixTransform,
    EuclideanTransform,
    FundamentalMatrixTransform,
    PiecewiseAffineTransform,
    PolynomialTransform,
    ProjectiveTransform,
    SimilarityTransform,
    ThinPlateSplineTransform,
    cylindrical_warp,
    deskew_document,
    detect_document_quad,
    dewarp_page,
    downscale_local_mean,
    estimate_skew_angle,
    estimate_transform,
    frt2,
    hough_circle,
    hough_circle_peaks,
    hough_ellipse,
    hough_line,
    hough_line_peaks,
    ifrt2,
    integral_image,
    integrate,
    iradon,
    iradon_cgls_3d,
    iradon_fdk,
    iradon_sart,
    map_coordinates,
    matrix_transform,
    order_angles_golden_ratio,
    probabilistic_hough_line,
    pyramid_collapse,
    pyramid_expand,
    pyramid_gaussian,
    pyramid_laplacian,
    pyramid_reduce,
    radon,
    remap,
    rescale,
    resize,
    resize_local_mean,
    rotate,
    seam_carve,
    spherical_warp,
    spline_filter,
    stitch_panorama,
    swirl,
    tilted_integral_image,
    trace_contours_bezier,
    warp,
    warp_coords,
    warp_document_quad,
    warp_mls,
    warp_polar,
    windowed_resample,
  };
}
