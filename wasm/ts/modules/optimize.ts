import {
  NDArray,
  NDArrayInput,
  asNDArray,
  readOutputArray,
  toVecDouble,
  translateWasmError,
  withWasmInput,
} from '../ndarray.js';
import { SlimCVWasmModule } from '../types.js';

export type RobustLossName = 'linear' | 'trivial' | 'huber' | 'soft_l1' | 'cauchy' | 'tukey';

export class OptimizeResult {
  x!: NDArray;
  cost!: number;
  grad_norm!: number;
  iterations!: number;
  nit!: number;
  nfev!: number;
  converged!: boolean;
  success!: boolean;

  constructor(fields: {
    x: NDArray;
    cost: number;
    grad_norm: number;
    iterations: number;
    nit: number;
    nfev: number;
    converged: boolean;
    success: boolean;
  }) {
    Object.assign(this, fields);
  }
}

export interface LeastSquaresOptions {
  jac?: ((x: Float64Array) => NDArray | Float64Array | number[] | number[][]) | '2-point' | '3-point' | null;
  bounds?: [NDArrayInput | number | null, NDArrayInput | number | null] | null;
  loss?: RobustLossName;
  f_scale?: number;
  ftol?: number;
  xtol?: number;
  gtol?: number;
  max_nfev?: number;
}

export interface MinimizeLbfgsOptions {
  bounds?: [NDArrayInput | number | null, NDArrayInput | number | null] | null;
  m?: number;
  gtol?: number;
  ftol?: number;
  max_iter?: number;
  jac?: boolean | ((x: Float64Array) => NDArray | Float64Array | number[]);
}

export interface BundleAdjustOptions {
  fixed_cams?: number;
  loss?: RobustLossName;
  f_scale?: number;
  max_iters?: number;
}

export class BundleAdjustResult {
  cam_poses!: NDArray;
  points_3d!: NDArray;
  initial_rmse!: number;
  final_rmse!: number;
  cost!: number;
  iterations!: number;
  nit!: number;
  converged!: boolean;
  success!: boolean;

  constructor(fields: {
    cam_poses: NDArray;
    points_3d: NDArray;
    initial_rmse: number;
    final_rmse: number;
    cost: number;
    iterations: number;
    nit: number;
    converged: boolean;
    success: boolean;
  }) {
    Object.assign(this, fields);
  }
}

function toFlatNumbers(val: unknown): number[] {
  if (val instanceof NDArray) {
    return Array.from(val.data as ArrayLike<number>);
  }
  if (ArrayBuffer.isView(val)) {
    return Array.from(val as unknown as ArrayLike<number>);
  }
  if (Array.isArray(val)) {
    if (val.length > 0 && Array.isArray(val[0])) {
      const out: number[] = [];
      for (const row of val as number[][]) {
        for (const v of row) out.push(Number(v));
      }
      return out;
    }
    return val.map(Number);
  }
  if (typeof val === 'number') {
    return [val];
  }
  throw new TypeError('Callback must return an array, TypedArray, or NDArray');
}

function normalizeBoundInput(val: NDArrayInput | number | null | undefined): NDArrayInput | null {
  if (val === null || val === undefined) return null;
  if (typeof val === 'number') return new Float64Array([val]);
  return val;
}

function withOptionalBounds<T>(
  mod: SlimCVWasmModule,
  bounds: [NDArrayInput | number | null, NDArrayInput | number | null] | null | undefined,
  fn: (
    lbPtr: number,
    lbDt: number,
    lbSh: any,
    hasLb: boolean,
    ubPtr: number,
    ubDt: number,
    ubSh: any,
    hasUb: boolean,
  ) => T,
): T {
  const lbIn = bounds ? normalizeBoundInput(bounds[0]) : null;
  const ubIn = bounds ? normalizeBoundInput(bounds[1]) : null;
  const emptyShape = toVecDouble(mod, []);
  try {
    const runWithLb = (lbPtr: number, lbDt: number, lbSh: any, hasLb: boolean): T => {
      if (ubIn === null) {
        return fn(lbPtr, lbDt, lbSh, hasLb, 0, 10, emptyShape, false);
      }
      return withWasmInput(mod, ubIn, (ubPtr, ubDt, ubSh) =>
        fn(lbPtr, lbDt, lbSh, hasLb, ubPtr, ubDt, ubSh, true),
      );
    };

    if (lbIn === null) {
      return runWithLb(0, 10, emptyShape, false);
    }
    return withWasmInput(mod, lbIn, (lbPtr, lbDt, lbSh) =>
      runWithLb(lbPtr, lbDt, lbSh, true),
    );
  } finally {
    emptyShape.delete();
  }
}

export function createOptimizeModule(mod: SlimCVWasmModule) {
  function least_squares(
    fun: (x: Float64Array) => NDArray | Float64Array | number[] | number,
    x0: NDArrayInput,
    options: LeastSquaresOptions = {},
  ): OptimizeResult {
    const {
      jac = null,
      bounds = null,
      loss = 'linear',
      f_scale = 1.0,
      ftol = 1e-10,
      xtol = 1e-10,
      gtol = 1e-10,
      max_nfev = 200,
    } = options;

    const funAdapter = (x: Float64Array) => toFlatNumbers(fun(x));
    const hasJac = typeof jac === 'function';
    const jacAdapter = hasJac ? (x: Float64Array) => toFlatNumbers(jac(x)) : null;

    return withWasmInput(mod, x0, (x0Ptr, x0Dt, x0Sh) =>
      withOptionalBounds(mod, bounds, (lbPtr, lbDt, lbSh, hasLb, ubPtr, ubDt, ubSh, hasUb) => {
        try {
          const res = mod.optimize_least_squares_js(
            x0Ptr, x0Dt, x0Sh,
            funAdapter,
            jacAdapter,
            hasJac,
            lbPtr, lbDt, lbSh, hasLb,
            ubPtr, ubDt, ubSh, hasUb,
            loss, f_scale, ftol, xtol, gtol, max_nfev,
          );
          try {
            const xArr = readOutputArray(mod, res.x);
            return new OptimizeResult({
              x: xArr,
              cost: res.cost,
              grad_norm: res.grad_norm,
              iterations: res.iterations,
              nit: res.iterations,
              nfev: res.nfev,
              converged: res.converged,
              success: res.converged,
            });
          } finally {
            res.delete();
          }
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function minimize_lbfgs(
    fun_and_grad: (x: Float64Array) => [number, NDArray | Float64Array | number[]] | number,
    x0: NDArrayInput,
    options: MinimizeLbfgsOptions = {},
  ): OptimizeResult {
    const {
      bounds = null,
      m = 10,
      gtol = 1e-8,
      ftol = 1e-12,
      max_iter = 200,
      jac = true,
    } = options;

    const hasSeparateJac = typeof jac === 'function';
    const analyticGrad = typeof jac === 'function' ? true : Boolean(jac);
    const funAdapter = (x: Float64Array) => {
      const out = fun_and_grad(x);
      if (analyticGrad && !hasSeparateJac) {
        const tuple = out as [number, NDArray | Float64Array | number[]];
        return [Number(tuple[0]), toFlatNumbers(tuple[1])];
      }
      return Number(out);
    };
    const jacAdapter = hasSeparateJac
      ? (x: Float64Array) => toFlatNumbers((jac as (x: Float64Array) => any)(x))
      : null;

    return withWasmInput(mod, x0, (x0Ptr, x0Dt, x0Sh) =>
      withOptionalBounds(mod, bounds, (lbPtr, lbDt, lbSh, hasLb, ubPtr, ubDt, ubSh, hasUb) => {
        try {
          const res = mod.optimize_minimize_lbfgs_js(
            x0Ptr, x0Dt, x0Sh,
            funAdapter,
            jacAdapter,
            hasSeparateJac,
            analyticGrad,
            lbPtr, lbDt, lbSh, hasLb,
            ubPtr, ubDt, ubSh, hasUb,
            m, gtol, ftol, max_iter,
          );
          try {
            const xArr = readOutputArray(mod, res.x);
            return new OptimizeResult({
              x: xArr,
              cost: res.cost,
              grad_norm: res.grad_norm,
              iterations: res.iterations,
              nit: res.iterations,
              nfev: res.nfev,
              converged: res.converged,
              success: res.converged,
            });
          } finally {
            res.delete();
          }
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function schur_bundle_adjust(
    cam_poses: NDArrayInput,
    points_3d: NDArrayInput,
    obs_cam_idx: NDArrayInput,
    obs_pt_idx: NDArrayInput,
    obs_uv: NDArrayInput,
    intrinsics: NDArrayInput,
    options: BundleAdjustOptions = {},
  ): BundleAdjustResult {
    const {
      fixed_cams = 1,
      loss = 'huber',
      f_scale = 1.0,
      max_iters = 50,
    } = options;

    return withWasmInput(mod, asNDArray(cam_poses), (posesPtr, posesDt, posesSh) =>
      withWasmInput(mod, asNDArray(points_3d), (ptsPtr, ptsDt, ptsSh) =>
        withWasmInput(mod, asNDArray(obs_cam_idx), (cIdxPtr, cIdxDt, cIdxSh) =>
          withWasmInput(mod, asNDArray(obs_pt_idx), (pIdxPtr, pIdxDt, pIdxSh) =>
            withWasmInput(mod, asNDArray(obs_uv), (uvPtr, uvDt, uvSh) =>
              withWasmInput(mod, asNDArray(intrinsics), (intrPtr, intrDt, intrSh) => {
                try {
                  const res = mod.optimize_schur_bundle_adjust(
                    posesPtr, posesDt, posesSh,
                    ptsPtr, ptsDt, ptsSh,
                    cIdxPtr, cIdxDt, cIdxSh,
                    pIdxPtr, pIdxDt, pIdxSh,
                    uvPtr, uvDt, uvSh,
                    intrPtr, intrDt, intrSh,
                    fixed_cams, loss, f_scale, max_iters,
                  );
                  try {
                    const outPoses = readOutputArray(mod, res.cam_poses);
                    const outPoints = readOutputArray(mod, res.points_3d);
                    return new BundleAdjustResult({
                      cam_poses: outPoses,
                      points_3d: outPoints,
                      initial_rmse: res.initial_rmse,
                      final_rmse: res.final_rmse,
                      cost: res.cost,
                      iterations: res.iterations,
                      nit: res.iterations,
                      converged: res.converged,
                      success: res.converged,
                    });
                  } finally {
                    res.delete();
                  }
                } catch (err) {
                  throw translateWasmError(mod, err);
                }
              }),
            ),
          ),
        ),
      ),
    );
  }

  return {
    OptimizeResult,
    BundleAdjustResult,
    least_squares,
    minimize_lbfgs,
    schur_bundle_adjust,
  };
}
