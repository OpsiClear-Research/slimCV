import {
  NDArray,
  readOutputArray,
  readOutputArrayList,
  translateWasmError,
  withInputBuffer,
} from '../ndarray.js';
import { AnyTypedArray, SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export function createLinalgModule(mod: SlimCVWasmModule) {
  function solve(a: ArrayInput, b: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, a, (aPtr, aDt, aSh) =>
        withInputBuffer(mod, b, (bPtr, bDt, bSh) =>
          readOutputArray(mod, mod.linalg_solve(aPtr, aDt, aSh, bPtr, bDt, bSh)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function inv(a: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, a, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_inv(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function pinv(a: ArrayInput, rcond: number | null = null): NDArray {
    const hasRcond = rcond !== null && rcond !== undefined;
    try {
      return withInputBuffer(mod, a, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_pinv(ptr, dt, sh, hasRcond, hasRcond ? rcond : 0.0)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function lu(a: ArrayInput): [NDArray, NDArray, NDArray] {
    try {
      const out = withInputBuffer(mod, a, (ptr, dt, sh) =>
        readOutputArrayList(mod, mod.linalg_lu(ptr, dt, sh)),
      );
      return [out[0], out[1], out[2]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function cholesky(a: ArrayInput, upper = false): NDArray {
    try {
      return withInputBuffer(mod, a, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_cholesky(ptr, dt, sh, upper)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function qr(a: ArrayInput, mode: 'reduced' | 'complete' = 'reduced'): [NDArray, NDArray] {
    try {
      const out = withInputBuffer(mod, a, (ptr, dt, sh) =>
        readOutputArrayList(mod, mod.linalg_qr(ptr, dt, sh, mode)),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function svd(a: ArrayInput, full_matrices = true): [NDArray, NDArray, NDArray] {
    try {
      const out = withInputBuffer(mod, a, (ptr, dt, sh) =>
        readOutputArrayList(mod, mod.linalg_svd(ptr, dt, sh, full_matrices)),
      );
      return [out[0], out[1], out[2]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function eigh(a: ArrayInput, UPLO: 'L' | 'U' = 'L'): [NDArray, NDArray] {
    try {
      const out = withInputBuffer(mod, a, (ptr, dt, sh) =>
        readOutputArrayList(mod, mod.linalg_eigh(ptr, dt, sh, UPLO)),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function lstsq(
    a: ArrayInput,
    b: ArrayInput,
    rcond: number | null = null,
  ): [NDArray, NDArray, number, NDArray] {
    const hasRcond = rcond !== null && rcond !== undefined;
    try {
      const out = withInputBuffer(mod, a, (aPtr, aDt, aSh) =>
        withInputBuffer(mod, b, (bPtr, bDt, bSh) =>
          readOutputArrayList(
            mod,
            mod.linalg_lstsq(aPtr, aDt, aSh, bPtr, bDt, bSh, hasRcond, hasRcond ? rcond : 0.0),
          ),
        ),
      );
      return [out[0], out[1], Number(out[2].data[0]), out[3]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function so3_exp(w: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, w, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_so3_exp(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function so3_log(R: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, R, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_so3_log(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function so3_left_jacobian(w: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, w, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_so3_left_jacobian(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function se3_exp(xi: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, xi, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_se3_exp(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function se3_log(T: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, T, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_se3_log(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function se3_inverse(T: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, T, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_se3_inverse(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function se3_compose(A: ArrayInput, B: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, A, (aPtr, aDt, aSh) =>
        withInputBuffer(mod, B, (bPtr, bDt, bSh) =>
          readOutputArray(mod, mod.linalg_se3_compose(aPtr, aDt, aSh, bPtr, bDt, bSh)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function quat_to_rot(q: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, q, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_quat_to_rot(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function rot_to_quat(R: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, R, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_rot_to_quat(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function quat_slerp(q0: ArrayInput, q1: ArrayInput, t: number): NDArray {
    try {
      return withInputBuffer(mod, q0, (q0Ptr, q0Dt, q0Sh) =>
        withInputBuffer(mod, q1, (q1Ptr, q1Dt, q1Sh) =>
          readOutputArray(mod, mod.linalg_quat_slerp(q0Ptr, q0Dt, q0Sh, q1Ptr, q1Dt, q1Sh, t)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function sparse_solve(
    rows: number,
    cols: number,
    row_ptr_or_coo_i: ArrayInput,
    col_idx: ArrayInput,
    data: ArrayInput,
    b: ArrayInput,
    options: {
      solver?: string;
      precond?: string;
      tol?: number;
      max_iter?: number;
    } = {},
  ): NDArray {
    const { solver = 'pcg', precond = 'amg', tol = 1e-10, max_iter = 1000 } = options;
    try {
      return withInputBuffer(mod, row_ptr_or_coo_i, (rPtr, rDt, rSh) =>
        withInputBuffer(mod, col_idx, (cPtr, cDt, cSh) =>
          withInputBuffer(mod, data, (dPtr, dDt, dSh) =>
            withInputBuffer(mod, b, (bPtr, bDt, bSh) =>
              readOutputArray(
                mod,
                mod.linalg_sparse_solve(
                  rows, cols,
                  rPtr, rDt, rSh,
                  cPtr, cDt, cSh,
                  dPtr, dDt, dSh,
                  bPtr, bDt, bSh,
                  solver, precond, tol, max_iter,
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

  function sparse_cholesky_solve(
    n: number,
    indptr: ArrayInput,
    indices: ArrayInput,
    data: ArrayInput,
    b: ArrayInput,
    options: { use_amd?: boolean } = {},
  ): NDArray {
    const { use_amd = true } = options;
    try {
      return withInputBuffer(mod, indptr, (pPtr, pDt, pSh) =>
        withInputBuffer(mod, indices, (iPtr, iDt, iSh) =>
          withInputBuffer(mod, data, (dPtr, dDt, dSh) =>
            withInputBuffer(mod, b, (bPtr, bDt, bSh) =>
              readOutputArray(
                mod,
                mod.linalg_sparse_cholesky_solve(
                  n,
                  pPtr, pDt, pSh,
                  iPtr, iDt, iSh,
                  dPtr, dDt, dSh,
                  bPtr, bDt, bSh,
                  use_amd,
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

  function poisson_solve_2d(
    rhs: ArrayInput,
    options: { screened_alpha?: number; boundary?: 'dirichlet' | 'neumann' } = {},
  ): NDArray {
    const { screened_alpha = 0.0, boundary = 'dirichlet' } = options;
    try {
      return withInputBuffer(mod, rhs, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_poisson_solve_2d(ptr, dt, sh, screened_alpha, boundary)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function poisson_solve_3d(
    rhs: ArrayInput,
    options: { screened_alpha?: number } = {},
  ): NDArray {
    const { screened_alpha = 0.0 } = options;
    try {
      return withInputBuffer(mod, rhs, (ptr, dt, sh) =>
        readOutputArray(mod, mod.linalg_poisson_solve_3d(ptr, dt, sh, screened_alpha)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function amd_order(n: number, indptr: ArrayInput, indices: ArrayInput): NDArray {
    try {
      return withInputBuffer(mod, indptr, (pPtr, pDt, pSh) =>
        withInputBuffer(mod, indices, (iPtr, iDt, iSh) =>
          readOutputArray(mod, mod.linalg_amd_order(n, pPtr, pDt, pSh, iPtr, iDt, iSh)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    solve,
    inv,
    pinv,
    lu,
    cholesky,
    qr,
    svd,
    eigh,
    lstsq,
    so3_exp,
    so3_log,
    so3_left_jacobian,
    se3_exp,
    se3_log,
    se3_inverse,
    se3_compose,
    quat_to_rot,
    rot_to_quat,
    quat_slerp,
    sparse_solve,
    sparse_cholesky_solve,
    poisson_solve_2d,
    poisson_solve_3d,
    amd_order,
  };
}
