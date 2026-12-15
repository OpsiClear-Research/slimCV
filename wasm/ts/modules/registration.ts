import { isOptionsObject } from '../helpers.js';
import {
  NDArray,
  asNDArray,
  readOutputArray,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
} from '../ndarray.js';
import { AnyTypedArray, DTypeName, SlimCVWasmModule } from '../types.js';

export type ArrayLikeInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export interface OpticalFlowIlkOptions {
  radius?: number;
  num_warp?: number;
  gaussian?: boolean;
  prefilter?: boolean;
  dtype?: DTypeName;
}

export interface OpticalFlowTvl1Options {
  attachment?: number;
  tightness?: number;
  num_warp?: number;
  num_iter?: number;
  tol?: number;
  prefilter?: boolean;
  dtype?: DTypeName;
}

export interface OpticalFlowPyrLkOptions {
  win_size?: number | readonly [number, number];
  max_level?: number;
  max_iters?: number;
  eps?: number;
  min_eig_threshold?: number;
  fb_threshold?: number | null;
}

export interface OpticalFlowDisOptions {
  preset?: 'ultrafast' | 'fast' | 'medium';
  finest_scale?: number | null;
  patch_size?: number;
  patch_stride?: number | null;
  grad_descent_iters?: number;
  variational_refinement_iters?: number;
  alpha?: number;
  delta?: number;
  gamma?: number;
}

export interface FindTransformEccOptions {
  motion_type?: 'translation' | 'euclidean' | 'affine' | 'homography';
  max_iters?: number;
  eps?: number;
  gauss_filt_size?: number;
}

export interface FourierMellinResult {
  angle: number;
  scale: number;
  shift: NDArray;
  matrix: NDArray;
}

export interface PhaseCrossCorrelationOptions {
  upsample_factor?: number;
  space?: 'real' | 'fourier';
  disambiguate?: boolean;
  reference_mask?: ArrayLikeInput | null;
  moving_mask?: ArrayLikeInput | null;
  overlap_ratio?: number;
  normalization?: 'phase' | null;
}

export interface RegisterMattesMiOptions {
  transform?: 'translation' | 'rigid' | 'affine' | string;
  num_bins?: number;
  levels?: number;
  max_iters?: number;
  tol?: number;
}

export interface RegisterMattesMiResult {
  matrix: NDArray;
  mi: number;
  warped: NDArray;
  converged: boolean;
}

export interface RegisterBsplineFfdOptions {
  grid_spacing?: number;
  metric?: 'ssd' | 'ncc' | 'mi' | string;
  reg_weight?: number;
  levels?: number;
  max_iters?: number;
}

export interface RegisterDemonsOptions {
  diffeomorphic?: boolean;
  sigma_fluid?: number;
  sigma_diff?: number;
  levels?: number;
  max_iters?: number;
  max_step?: number;
}

export interface RegisterSynOptions {
  sigma_grad?: number;
  sigma_total?: number;
  levels?: number;
  max_iters?: number;
  step_size?: number;
}

export interface RegisterSynResult {
  warped_moving: NDArray;
  warped_fixed: NDArray;
  forward_flow: NDArray;
  inverse_flow: NDArray;
}

function resolveFlowFloat32(dtype?: DTypeName): boolean {
  if (dtype === undefined || dtype === 'float32') return true;
  if (dtype === 'float64') return false;
  throw new Error(`Unsupported optical flow dtype '${dtype}'; expected 'float32' or 'float64'`);
}

function fft1d(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  if (n <= 1) return;
  if ((n & (n - 1)) === 0) {
    for (let i = 1, j = 0; i < n; ++i) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        const tr = re[i]; re[i] = re[j]; re[j] = tr;
        const ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    const sign = inverse ? 1 : -1;
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1;
      const ang = (sign * 2 * Math.PI) / len;
      const wStepR = Math.cos(ang);
      const wStepI = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let wr = 1.0;
        let wi = 0.0;
        for (let j = 0; j < half; ++j) {
          const uR = re[i + j];
          const uI = im[i + j];
          const vR = re[i + j + half] * wr - im[i + j + half] * wi;
          const vI = re[i + j + half] * wi + im[i + j + half] * wr;
          re[i + j] = uR + vR;
          im[i + j] = uI + vI;
          re[i + j + half] = uR - vR;
          im[i + j + half] = uI - vI;
          const nextR = wr * wStepR - wi * wStepI;
          wi = wr * wStepI + wi * wStepR;
          wr = nextR;
        }
      }
    }
    if (inverse) {
      for (let i = 0; i < n; ++i) {
        re[i] /= n;
        im[i] /= n;
      }
    }
    return;
  }
  const outR = new Float64Array(n);
  const outI = new Float64Array(n);
  const sign = inverse ? 1 : -1;
  const scale = inverse ? 1 / n : 1;
  for (let k = 0; k < n; ++k) {
    let sr = 0.0;
    let si = 0.0;
    for (let t = 0; t < n; ++t) {
      const ang = (sign * 2 * Math.PI * k * t) / n;
      const c = Math.cos(ang);
      const s = Math.sin(ang);
      sr += re[t] * c - im[t] * s;
      si += re[t] * s + im[t] * c;
    }
    outR[k] = sr * scale;
    outI[k] = si * scale;
  }
  re.set(outR);
  im.set(outI);
}

function fftNd(re: Float64Array, im: Float64Array, shape: readonly number[], inverse: boolean): void {
  const ndim = shape.length;
  const total = re.length;
  let stride = 1;
  for (let ax = ndim - 1; ax >= 0; --ax) {
    const len = shape[ax];
    const outerStep = stride * len;
    const lineR = new Float64Array(len);
    const lineI = new Float64Array(len);
    for (let outer = 0; outer < total; outer += outerStep) {
      for (let inner = 0; inner < stride; ++inner) {
        for (let k = 0; k < len; ++k) {
          const idx = outer + k * stride + inner;
          lineR[k] = re[idx];
          lineI[k] = im[idx];
        }
        fft1d(lineR, lineI, inverse);
        for (let k = 0; k < len; ++k) {
          const idx = outer + k * stride + inner;
          re[idx] = lineR[k];
          im[idx] = lineI[k];
        }
      }
    }
    stride = outerStep;
  }
}

function extractComplex(arr: NDArray): { re: Float64Array; im: Float64Array } {
  const n = arr.size;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  if (arr.dtype === 'complex64' || arr.dtype === 'complex128') {
    const src = arr.data as Float32Array | Float64Array;
    for (let i = 0; i < n; ++i) {
      re[i] = src[2 * i];
      im[i] = src[2 * i + 1];
    }
  } else {
    const src = arr.data;
    for (let i = 0; i < n; ++i) {
      re[i] = Number((src as any)[i]);
    }
  }
  return { re, im };
}

function phaseCrossCorrelationGeneral(
  refArr: NDArray,
  movArr: NDArray,
  upsampleFactor: number,
  space: 'real' | 'fourier',
  disambiguate: boolean,
  refMask: NDArray | null,
  movMask: NDArray | null,
  overlapRatio: number,
  normalizePhase: boolean,
): [NDArray, number, number] {
  const shape = refArr.shape;
  const ndim = shape.length;
  const total = refArr.size;

  if (refMask || movMask) {
    if (space !== 'real') {
      throw new Error('Masked phase cross-correlation requires space="real"');
    }
    const rMask = refMask ? refMask.data : null;
    const mMask = movMask ? movMask.data : null;
    const rData = refArr.data;
    const mData = movArr.data;

    const fRe = new Float64Array(total);
    const mRe = new Float64Array(total);
    const f2Re = new Float64Array(total);
    const m2Re = new Float64Array(total);
    const mrRe = new Float64Array(total);
    const mmRe = new Float64Array(total);

    for (let i = 0; i < total; ++i) {
      const rv = rMask && Number((rMask as any)[i]) === 0 ? 0.0 : Number((rData as any)[i]);
      const mv = mMask && Number((mMask as any)[i]) === 0 ? 0.0 : Number((mData as any)[i]);
      const mr = rMask ? (Number((rMask as any)[i]) !== 0 ? 1.0 : 0.0) : 1.0;
      const mm = mMask ? (Number((mMask as any)[i]) !== 0 ? 1.0 : 0.0) : 1.0;
      fRe[i] = rv;
      mRe[i] = mv;
      f2Re[i] = rv * rv;
      m2Re[i] = mv * mv;
      mrRe[i] = mr;
      mmRe[i] = mm;
    }

    // Pad to 2 * shape - 1 for linear correlation
    const padShape = shape.map((s) => 2 * s - 1);
    const padTotal = padShape.reduce((a, b) => a * b, 1);
    const padEmbed = (src: Float64Array): { re: Float64Array; im: Float64Array } => {
      const re = new Float64Array(padTotal);
      const im = new Float64Array(padTotal);
      const strides = new Array<number>(ndim);
      const padStrides = new Array<number>(ndim);
      let s1 = 1;
      let s2 = 1;
      for (let d = ndim - 1; d >= 0; --d) {
        strides[d] = s1;
        padStrides[d] = s2;
        s1 *= shape[d];
        s2 *= padShape[d];
      }
      for (let i = 0; i < total; ++i) {
        let rem = i;
        let dstIdx = 0;
        for (let d = 0; d < ndim; ++d) {
          const coord = Math.floor(rem / strides[d]);
          rem -= coord * strides[d];
          dstIdx += coord * padStrides[d];
        }
        re[dstIdx] = src[i];
      }
      fftNd(re, im, padShape, false);
      return { re, im };
    };

    const F = padEmbed(fRe);
    const M = padEmbed(mRe);
    const F2 = padEmbed(f2Re);
    const M2 = padEmbed(m2Re);
    const MR = padEmbed(mrRe);
    const MM = padEmbed(mmRe);

    const mulConjIfft = (aR: Float64Array, aI: Float64Array, bR: Float64Array, bI: Float64Array): Float64Array => {
      const r = new Float64Array(padTotal);
      const im = new Float64Array(padTotal);
      for (let i = 0; i < padTotal; ++i) {
        r[i] = aR[i] * bR[i] + aI[i] * bI[i];
        im[i] = aI[i] * bR[i] - aR[i] * bI[i];
      }
      fftNd(r, im, padShape, true);
      return r;
    };

    const num = mulConjIfft(F.re, F.im, M.re, M.im);
    const overlap = mulConjIfft(MR.re, MR.im, MM.re, MM.im);
    const sumF = mulConjIfft(F.re, F.im, MM.re, MM.im);
    const sumM = mulConjIfft(MR.re, MR.im, M.re, M.im);
    const sumF2 = mulConjIfft(F2.re, F2.im, MM.re, MM.im);
    const sumM2 = mulConjIfft(MR.re, MR.im, M2.re, M2.im);

    let maxOverlap = 0.0;
    for (let i = 0; i < padTotal; ++i) {
      if (overlap[i] > maxOverlap) maxOverlap = overlap[i];
    }
    const minOverlap = overlapRatio * maxOverlap;
    let bestVal = -Infinity;
    let bestFlat = 0;
    for (let i = 0; i < padTotal; ++i) {
      const nPix = overlap[i];
      if (nPix < minOverlap || nPix <= 0.5) continue;
      const cov = num[i] - (sumF[i] * sumM[i]) / nPix;
      const varF = Math.max(0.0, sumF2[i] - (sumF[i] * sumF[i]) / nPix);
      const varM = Math.max(0.0, sumM2[i] - (sumM[i] * sumM[i]) / nPix);
      const denom = Math.sqrt(varF * varM);
      if (denom <= 0.0) continue;
      const corr = cov / denom;
      if (corr > bestVal) {
        bestVal = corr;
        bestFlat = i;
      }
    }

    const padStrides = new Array<number>(ndim);
    let s = 1;
    for (let d = ndim - 1; d >= 0; --d) {
      padStrides[d] = s;
      s *= padShape[d];
    }
    const shifts = new Float64Array(ndim);
    let rem = bestFlat;
    for (let d = 0; d < ndim; ++d) {
      let c = Math.floor(rem / padStrides[d]);
      rem -= c * padStrides[d];
      if (c > padShape[d] / 2) c -= padShape[d];
      shifts[d] = c;
    }
    return [new NDArray(shifts, [ndim], 'float64'), Number.NaN, Number.NaN];
  }

  let refSpec: { re: Float64Array; im: Float64Array };
  let movSpec: { re: Float64Array; im: Float64Array };
  if (space === 'fourier') {
    refSpec = extractComplex(refArr);
    movSpec = extractComplex(movArr);
  } else {
    refSpec = extractComplex(refArr);
    movSpec = extractComplex(movArr);
    fftNd(refSpec.re, refSpec.im, shape, false);
    fftNd(movSpec.re, movSpec.im, shape, false);
  }

  const prodRe = new Float64Array(total);
  const prodIm = new Float64Array(total);
  const eps = Number.EPSILON;
  for (let i = 0; i < total; ++i) {
    const ar = refSpec.re[i];
    const ai = refSpec.im[i];
    const br = movSpec.re[i];
    const bi = movSpec.im[i];
    let pr = ar * br + ai * bi;
    let pi = ai * br - ar * bi;
    if (normalizePhase) {
      const mag = Math.hypot(pr, pi);
      if (mag > eps) {
        pr /= mag;
        pi /= mag;
      } else {
        pr = 0.0;
        pi = 0.0;
      }
    }
    prodRe[i] = pr;
    prodIm[i] = pi;
  }

  const ccRe = new Float64Array(prodRe);
  const ccIm = new Float64Array(prodIm);
  fftNd(ccRe, ccIm, shape, true);

  let maxMag = -1.0;
  let maxIdx = 0;
  for (let i = 0; i < total; ++i) {
    const mag = Math.hypot(ccRe[i], ccIm[i]);
    if (mag > maxMag) {
      maxMag = mag;
      maxIdx = i;
    }
  }

  const strides = new Array<number>(ndim);
  let st = 1;
  for (let d = ndim - 1; d >= 0; --d) {
    strides[d] = st;
    st *= shape[d];
  }
  const shifts = new Float64Array(ndim);
  let rem = maxIdx;
  for (let d = 0; d < ndim; ++d) {
    const c = Math.floor(rem / strides[d]);
    rem -= c * strides[d];
    const midpoint = Math.floor(shape[d] / 2);
    shifts[d] = c > midpoint ? c - shape[d] : c;
  }

  let ccMaxRe = ccRe[maxIdx];
  let ccMaxIm = ccIm[maxIdx];

  if (upsampleFactor > 1) {
    // Refine shift by evaluating local DFT in upsampled region around initial peak
    const region = Math.ceil(upsampleFactor * 1.5);
    const halfReg = Math.floor(region / 2);
    const dftShift = shifts.map((v) => Math.round(v * upsampleFactor) / upsampleFactor);
    const gridTotal = Math.pow(region, ndim);
    const coords = new Float64Array(gridTotal * ndim);
    for (let idx = 0; idx < gridTotal; ++idx) {
      let r = idx;
      for (let d = ndim - 1; d >= 0; --d) {
        const g = r % region;
        r = Math.floor(r / region);
        coords[idx * ndim + d] = dftShift[d] + (g - halfReg) / upsampleFactor;
      }
    }
    let bestMag = -1.0;
    let bestSubIdx = 0;
    let bestR = 0.0;
    let bestI = 0.0;
    const freqs = new Int32Array(ndim);
    for (let g = 0; g < gridTotal; ++g) {
      let sumR = 0.0;
      let sumI = 0.0;
      for (let i = 0; i < total; ++i) {
        let rr = i;
        let phase = 0.0;
        for (let d = 0; d < ndim; ++d) {
          const k = Math.floor(rr / strides[d]);
          rr -= k * strides[d];
          const fk = k >= Math.ceil(shape[d] / 2) ? k - shape[d] : k;
          freqs[d] = fk;
          phase += (2 * Math.PI * fk * coords[g * ndim + d]) / shape[d];
        }
        const c = Math.cos(phase);
        const s = Math.sin(phase);
        sumR += prodRe[i] * c - prodIm[i] * s;
        sumI += prodRe[i] * s + prodIm[i] * c;
      }
      sumR /= total;
      sumI /= total;
      const mag = Math.hypot(sumR, sumI);
      if (mag > bestMag) {
        bestMag = mag;
        bestSubIdx = g;
        bestR = sumR;
        bestI = sumI;
      }
    }
    for (let d = 0; d < ndim; ++d) {
      shifts[d] = coords[bestSubIdx * ndim + d];
    }
    ccMaxRe = bestR;
    ccMaxIm = bestI;
  }

  for (let d = 0; d < ndim; ++d) {
    if (shape[d] === 1) shifts[d] = 0.0;
  }

  if (disambiguate && space === 'real') {
    const candidateOffsets: number[][] = [[]];
    for (let d = 0; d < ndim; ++d) {
      const s0 = shifts[d];
      const opts = [s0];
      if (s0 > 0) opts.push(s0 - shape[d]);
      else if (s0 < 0) opts.push(s0 + shape[d]);
      const next: number[][] = [];
      for (const prefix of candidateOffsets) {
        for (const o of opts) next.push([...prefix, o]);
      }
      candidateOffsets.splice(0, candidateOffsets.length, ...next);
    }
    const rData = refArr.data;
    const mData = movArr.data;
    let bestScore = -Infinity;
    let bestCandidate = candidateOffsets[0];
    for (const cand of candidateOffsets) {
      const intShift = cand.map((v) => Math.round(v));
      let score = 0.0;
      for (let i = 0; i < total; ++i) {
        let rr = i;
        let valid = true;
        let movIdx = 0;
        for (let d = 0; d < ndim; ++d) {
          const coord = Math.floor(rr / strides[d]);
          rr -= coord * strides[d];
          const mCoord = coord - intShift[d];
          if (mCoord < 0 || mCoord >= shape[d]) {
            valid = false;
            break;
          }
          movIdx += mCoord * strides[d];
        }
        if (valid) {
          score += Number((rData as any)[i]) * Number((mData as any)[movIdx]);
        }
      }
      if (score > bestScore) {
        bestScore = score;
        bestCandidate = cand;
      }
    }
    for (let d = 0; d < ndim; ++d) shifts[d] = bestCandidate[d];
  }

  let refPow = 0.0;
  let movPow = 0.0;
  for (let i = 0; i < total; ++i) {
    refPow += refSpec.re[i] * refSpec.re[i] + refSpec.im[i] * refSpec.im[i];
    movPow += movSpec.re[i] * movSpec.re[i] + movSpec.im[i] * movSpec.im[i];
  }
  const ccMag = Math.hypot(ccMaxRe, ccMaxIm);
  const error = refPow > 0 ? Math.max(0.0, 1.0 - (ccMag * ccMag) / (refPow * movPow)) : 1.0;
  const phasediff = Math.atan2(ccMaxIm, ccMaxRe);

  return [new NDArray(shifts, [ndim], 'float64'), Math.sqrt(error), phasediff];
}

export function createRegistrationModule(mod: SlimCVWasmModule) {
  function optical_flow_ilk(
    reference_image: ArrayLikeInput,
    moving_image: ArrayLikeInput,
    options: OpticalFlowIlkOptions = {},
  ): NDArray {
    const {
      radius = 7,
      num_warp = 10,
      gaussian = false,
      prefilter = false,
      dtype = 'float32',
    } = options;
    const useFloat32 = resolveFlowFloat32(dtype);
    try {
      const refArr = asNDArray(reference_image);
      const movArr = asNDArray(moving_image);
      const refData = refArr.data;
      const movData = movArr.data;
      const sameInput =
        refData === movData ||
        (
          refArr.dtype === movArr.dtype &&
          refData.buffer === movData.buffer &&
          refData.byteOffset === movData.byteOffset &&
          refData.byteLength === movData.byteLength
        );
      return withInputBuffer(mod, refArr, (rPtr, rDt, rShape) => {
        const run = (mPtr: typeof rPtr, mDt: typeof rDt, mShape: typeof rShape): NDArray => {
          const out = mod.registration_optical_flow_ilk(
            rPtr, rDt, rShape,
            mPtr, mDt, mShape,
            useFloat32, radius, num_warp, gaussian, prefilter,
          );
          return readOutputArray(mod, out);
        };
        if (sameInput) {
          return run(rPtr, rDt, rShape);
        }
        return withInputBuffer(mod, movArr, run);
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function optical_flow_tvl1(
    reference_image: ArrayLikeInput,
    moving_image: ArrayLikeInput,
    options: OpticalFlowTvl1Options = {},
  ): NDArray {
    const {
      attachment = 15,
      tightness = 0.3,
      num_warp = 5,
      num_iter = 10,
      tol = 1e-4,
      prefilter = false,
      dtype = 'float32',
    } = options;
    const useFloat32 = resolveFlowFloat32(dtype);
    try {
      return withInputBuffer(mod, reference_image, (rPtr, rDt, rShape) =>
        withInputBuffer(mod, moving_image, (mPtr, mDt, mShape) => {
          const out = mod.registration_optical_flow_tvl1(
            rPtr, rDt, rShape,
            mPtr, mDt, mShape,
            useFloat32, attachment, tightness, num_warp, num_iter, tol, prefilter,
          );
          return readOutputArray(mod, out);
        }),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function phase_cross_correlation(
    reference_image: ArrayLikeInput,
    moving_image: ArrayLikeInput,
    options: PhaseCrossCorrelationOptions = {},
  ): [NDArray, number, number] {
    const {
      upsample_factor = 1,
      space = 'real',
      disambiguate = false,
      reference_mask = null,
      moving_mask = null,
      overlap_ratio = 0.3,
      normalization = 'phase',
    } = options;

    if (space !== 'real' && space !== 'fourier') {
      throw new Error(`Invalid space '${space}'; expected 'real' or 'fourier'`);
    }
    if (normalization !== 'phase' && normalization !== null && normalization !== undefined) {
      throw new Error(`Invalid normalization '${normalization}'; expected 'phase' or null`);
    }
    if (!Number.isInteger(upsample_factor) || upsample_factor < 1) {
      throw new Error(`upsample_factor must be a positive integer, got ${upsample_factor}`);
    }

    const refArr = asNDArray(reference_image);
    const movArr = asNDArray(moving_image);
    if (refArr.ndim !== movArr.ndim || refArr.shape.some((d, i) => d !== movArr.shape[i])) {
      throw new Error('reference_image and moving_image must have identical shapes');
    }
    const normalizePhase = normalization === 'phase';

    if (
      reference_mask === null &&
      moving_mask === null &&
      !disambiguate &&
      refArr.ndim === 2 &&
      upsample_factor <= 32 &&
      refArr.shape[0] > 0 &&
      refArr.shape[1] > 0 &&
      refArr.shape[0] <= 8192 &&
      refArr.shape[1] <= 8192 &&
      refArr.size <= 4 * 1024 * 1024
    ) {
      try {
        const refData = refArr.data;
        const movData = movArr.data;
        const sameInput =
          refData === movData ||
          (
            refArr.dtype === movArr.dtype &&
            refData.buffer === movData.buffer &&
            refData.byteOffset === movData.byteOffset &&
            refData.byteLength === movData.byteLength
          );

        return withInputBuffer(mod, refArr, (rPtr, rDt, rShape) => {
          const correlate = (
            mPtr: typeof rPtr,
            mDt: typeof rDt,
            mShape: typeof rShape,
          ): [NDArray, number, number] => {
            const res = mod.registration_phase_cross_correlation(
              rPtr, rDt, rShape,
              mPtr, mDt, mShape,
              upsample_factor, space === 'fourier', normalizePhase,
            );
            try {
              const shift = readOutputArray(mod, res.shift);
              return [shift, res.error, res.phasediff];
            } finally {
              res.delete();
            }
          };

          if (sameInput) {
            return correlate(rPtr, rDt, rShape);
          }
          return withInputBuffer(mod, movArr, correlate);
        });
      } catch {
        // Fall through to general path if C++ refused (e.g. non-finite/branch cut)
      }
    }

    const rMask = reference_mask != null ? asNDArray(reference_mask) : null;
    const mMask = moving_mask != null ? asNDArray(moving_mask) : null;
    return phaseCrossCorrelationGeneral(
      refArr, movArr, upsample_factor, space, disambiguate, rMask, mMask, overlap_ratio, normalizePhase,
    );
  }

  function optical_flow_pyrlk(
    prev_img: ArrayLikeInput,
    next_img: ArrayLikeInput,
    prev_pts: ArrayLikeInput,
    next_pts_or_opts: ArrayLikeInput | OpticalFlowPyrLkOptions | null = null,
    options: OpticalFlowPyrLkOptions = {},
  ): [NDArray, NDArray, NDArray] {
    let next_pts: ArrayLikeInput | null = null;
    let opts = options;
    if (isOptionsObject(next_pts_or_opts)) {
      opts = next_pts_or_opts as OpticalFlowPyrLkOptions;
    } else {
      next_pts = next_pts_or_opts;
    }
    const {
      win_size = [21, 21],
      max_level = 3,
      max_iters = 30,
      eps = 0.01,
      min_eig_threshold = 1e-4,
      fb_threshold = null,
    } = opts;
    const [winW, winH] = typeof win_size === 'number' ? [win_size, win_size] : win_size;
    if (!Number.isInteger(winW) || !Number.isInteger(winH) || winW < 1 || winW > 1024 || winH < 1 || winH > 1024) {
      throw new Error('win_size entries must be integers in 1..1024');
    }
    if (max_level < 0 || max_iters < 1) {
      throw new Error('max_level must be >= 0 and max_iters must be >= 1');
    }
    if (!Number.isFinite(eps) || eps < 0 || !Number.isFinite(min_eig_threshold) || min_eig_threshold < 0) {
      throw new Error('eps and min_eig_threshold must be finite and non-negative');
    }
    if (fb_threshold !== null && fb_threshold !== undefined && (!Number.isFinite(fb_threshold) || fb_threshold < 0)) {
      throw new Error('fb_threshold must be finite and non-negative');
    }
    const fbVal = fb_threshold === null || fb_threshold === undefined ? -1.0 : fb_threshold;
    try {
      return withInputBuffer(mod, prev_img, (pPtr, pDt, pSh) =>
        withInputBuffer(mod, next_img, (nPtr, nDt, nSh) =>
          withInputBuffer(mod, prev_pts, (ptsPtr, ptsDt, ptsSh) =>
            withOptionalInputBuffer(mod, next_pts, (gPtr, gDt, gSh, gArr) => {
              const res = mod.registration_optical_flow_pyrlk(
                pPtr, pDt, pSh,
                nPtr, nDt, nSh,
                ptsPtr, ptsDt, ptsSh,
                gArr !== null,
                gPtr, gDt, gSh,
                winW | 0, winH | 0, max_level | 0, max_iters | 0,
                eps, min_eig_threshold, fbVal,
              );
              try {
                return [
                  readOutputArray(mod, res.next_pts),
                  readOutputArray(mod, res.status),
                  readOutputArray(mod, res.err),
                ];
              } finally {
                res.delete();
              }
            }),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function optical_flow_dis(
    prev_img: ArrayLikeInput,
    next_img: ArrayLikeInput,
    options: OpticalFlowDisOptions = {},
  ): NDArray {
    const {
      preset = 'fast',
      finest_scale = null,
      patch_size = 8,
      patch_stride = null,
      grad_descent_iters = 16,
      variational_refinement_iters = 5,
      alpha = 20.0,
      delta = 5.0,
      gamma = 10.0,
    } = options;
    if (finest_scale !== null && finest_scale !== undefined && finest_scale < 0) {
      throw new Error('finest_scale must be >= 0');
    }
    if (patch_size < 2) {
      throw new Error('patch_size must be >= 2');
    }
    if (patch_stride !== null && patch_stride !== undefined && patch_stride < 1) {
      throw new Error('patch_stride must be >= 1');
    }
    if (grad_descent_iters < 0 || variational_refinement_iters < 0) {
      throw new Error('iteration counts must be non-negative');
    }
    if (
      !Number.isFinite(alpha) || alpha < 0 ||
      !Number.isFinite(delta) || delta < 0 ||
      !Number.isFinite(gamma) || gamma < 0
    ) {
      throw new Error('alpha, delta, and gamma must be finite and non-negative');
    }
    try {
      return withInputBuffer(mod, prev_img, (pPtr, pDt, pSh) =>
        withInputBuffer(mod, next_img, (nPtr, nDt, nSh) =>
          readOutputArray(
            mod,
            mod.registration_optical_flow_dis(
              pPtr, pDt, pSh,
              nPtr, nDt, nSh,
              preset,
              finest_scale ?? -1,
              patch_size | 0,
              patch_stride ?? -1,
              grad_descent_iters | 0,
              variational_refinement_iters | 0,
              alpha, delta, gamma,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function find_transform_ecc(
    template_image: ArrayLikeInput,
    input_image: ArrayLikeInput,
    warp_or_opts: ArrayLikeInput | FindTransformEccOptions | null = null,
    options: FindTransformEccOptions = {},
  ): [number, NDArray] {
    let warp_matrix: ArrayLikeInput | null = null;
    let opts = options;
    if (isOptionsObject(warp_or_opts)) {
      opts = warp_or_opts as FindTransformEccOptions;
    } else {
      warp_matrix = warp_or_opts;
    }
    const {
      motion_type = 'affine',
      max_iters = 50,
      eps = 1e-6,
      gauss_filt_size = 5,
    } = opts;
    try {
      return withInputBuffer(mod, template_image, (tPtr, tDt, tSh) =>
        withInputBuffer(mod, input_image, (iPtr, iDt, iSh) =>
          withOptionalInputBuffer(mod, warp_matrix, (wPtr, wDt, wSh) => {
            const res = mod.registration_find_transform_ecc(
              tPtr, tDt, tSh,
              iPtr, iDt, iSh,
              wPtr, wDt, wSh,
              motion_type, max_iters | 0, eps, gauss_filt_size | 0,
            );
            try {
              const cc = res.cc;
              const mat = readOutputArray(mod, res.warp_matrix);
              return [cc, mat];
            } finally {
              res.delete();
            }
          }),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function fourier_mellin(
    ref: ArrayLikeInput,
    mov: ArrayLikeInput,
  ): FourierMellinResult {
    try {
      return withInputBuffer(mod, ref, (rPtr, rDt, rSh) =>
        withInputBuffer(mod, mov, (mPtr, mDt, mSh) => {
          const res = mod.registration_fourier_mellin(rPtr, rDt, rSh, mPtr, mDt, mSh);
          try {
            return {
              angle: res.angle,
              scale: res.scale,
              shift: readOutputArray(mod, res.shift),
              matrix: readOutputArray(mod, res.matrix),
            };
          } finally {
            res.delete();
          }
        }),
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

  function register_mattes_mi(
    fixed: ArrayLikeInput,
    moving: ArrayLikeInput,
    options: RegisterMattesMiOptions = {},
  ): RegisterMattesMiResult {
    const {
      transform = 'rigid',
      num_bins = 32,
      levels = 3,
      max_iters = 100,
      tol = 1e-6,
    } = options;
    if (!Number.isInteger(num_bins) || num_bins < 6) {
      throw new Error('num_bins must be an integer >= 6');
    }
    if (!Number.isInteger(levels) || levels < 1 || !Number.isInteger(max_iters) || max_iters < 1) {
      throw new Error('levels and max_iters must be integers >= 1');
    }
    if (!Number.isFinite(tol) || tol <= 0) {
      throw new Error('tol must be positive and finite');
    }
    try {
      const res = withInputBuffer(mod, fixed, (fPtr, fDt, fSh) =>
        withInputBuffer(mod, moving, (mPtr, mDt, mSh) =>
          mod.registration_register_mattes_mi(
            fPtr, fDt, fSh,
            mPtr, mDt, mSh,
            transform,
            num_bins | 0,
            levels | 0,
            max_iters | 0,
            tol,
          ),
        ),
      );
      try {
        return {
          matrix: readOutputArray(mod, res.matrix),
          mi: Number(res.mi),
          warped: readOutputArray(mod, res.warped),
          converged: Boolean(res.converged),
        };
      } catch (err) {
        deleteWasmArrays(res.matrix, res.warped);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function register_bspline_ffd(
    fixed: ArrayLikeInput,
    moving: ArrayLikeInput,
    options: RegisterBsplineFfdOptions = {},
  ): [NDArray, NDArray, NDArray] {
    const {
      grid_spacing = 16,
      metric = 'ssd',
      reg_weight = 0.01,
      levels = 3,
      max_iters = 60,
    } = options;
    if (!Number.isInteger(grid_spacing) || grid_spacing < 2) {
      throw new Error('grid_spacing must be an integer >= 2');
    }
    if (!Number.isFinite(reg_weight) || reg_weight < 0) {
      throw new Error('reg_weight must be finite and non-negative');
    }
    if (!Number.isInteger(levels) || levels < 1 || !Number.isInteger(max_iters) || max_iters < 1) {
      throw new Error('levels and max_iters must be integers >= 1');
    }
    try {
      const res = withInputBuffer(mod, fixed, (fPtr, fDt, fSh) =>
        withInputBuffer(mod, moving, (mPtr, mDt, mSh) =>
          mod.registration_register_bspline_ffd(
            fPtr, fDt, fSh,
            mPtr, mDt, mSh,
            grid_spacing | 0,
            metric,
            reg_weight,
            levels | 0,
            max_iters | 0,
          ),
        ),
      );
      try {
        return [
          readOutputArray(mod, res.warped),
          readOutputArray(mod, res.disp_y),
          readOutputArray(mod, res.disp_x),
        ];
      } catch (err) {
        deleteWasmArrays(res.warped, res.disp_y, res.disp_x);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function register_demons(
    fixed: ArrayLikeInput,
    moving: ArrayLikeInput,
    options: RegisterDemonsOptions = {},
  ): [NDArray, NDArray, NDArray] {
    const {
      diffeomorphic = true,
      sigma_fluid = 1.0,
      sigma_diff = 2.0,
      levels = 3,
      max_iters = 40,
      max_step = 2.0,
    } = options;
    if (
      !Number.isFinite(sigma_fluid) || sigma_fluid < 0 ||
      !Number.isFinite(sigma_diff) || sigma_diff < 0 ||
      !Number.isFinite(max_step) || max_step <= 0
    ) {
      throw new Error('sigma_fluid, sigma_diff must be >= 0 and max_step must be > 0');
    }
    if (!Number.isInteger(levels) || levels < 1 || !Number.isInteger(max_iters) || max_iters < 1) {
      throw new Error('levels and max_iters must be integers >= 1');
    }
    try {
      const res = withInputBuffer(mod, fixed, (fPtr, fDt, fSh) =>
        withInputBuffer(mod, moving, (mPtr, mDt, mSh) =>
          mod.registration_register_demons(
            fPtr, fDt, fSh,
            mPtr, mDt, mSh,
            Boolean(diffeomorphic),
            sigma_fluid,
            sigma_diff,
            levels | 0,
            max_iters | 0,
            max_step,
          ),
        ),
      );
      try {
        return [
          readOutputArray(mod, res.warped),
          readOutputArray(mod, res.disp_y),
          readOutputArray(mod, res.disp_x),
        ];
      } catch (err) {
        deleteWasmArrays(res.warped, res.disp_y, res.disp_x);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function register_syn(
    fixed: ArrayLikeInput,
    moving: ArrayLikeInput,
    options: RegisterSynOptions = {},
  ): RegisterSynResult {
    const {
      sigma_grad = 3.0,
      sigma_total = 0.5,
      levels = 3,
      max_iters = 30,
      step_size = 0.25,
    } = options;
    if (
      !Number.isFinite(sigma_grad) || sigma_grad < 0 ||
      !Number.isFinite(sigma_total) || sigma_total < 0 ||
      !Number.isFinite(step_size) || step_size <= 0
    ) {
      throw new Error('sigma_grad, sigma_total must be >= 0 and step_size must be > 0');
    }
    if (!Number.isInteger(levels) || levels < 1 || !Number.isInteger(max_iters) || max_iters < 1) {
      throw new Error('levels and max_iters must be integers >= 1');
    }
    try {
      const res = withInputBuffer(mod, fixed, (fPtr, fDt, fSh) =>
        withInputBuffer(mod, moving, (mPtr, mDt, mSh) =>
          mod.registration_register_syn(
            fPtr, fDt, fSh,
            mPtr, mDt, mSh,
            sigma_grad,
            sigma_total,
            levels | 0,
            max_iters | 0,
            step_size,
          ),
        ),
      );
      try {
        return {
          warped_moving: readOutputArray(mod, res.warped_moving),
          warped_fixed: readOutputArray(mod, res.warped_fixed),
          forward_flow: readOutputArray(mod, res.forward_flow),
          inverse_flow: readOutputArray(mod, res.inverse_flow),
        };
      } catch (err) {
        deleteWasmArrays(res.warped_moving, res.warped_fixed, res.forward_flow, res.inverse_flow);
        throw err;
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    find_transform_ecc,
    fourier_mellin,
    optical_flow_dis,
    optical_flow_ilk,
    optical_flow_tvl1,
    optical_flow_pyrlk,
    phase_cross_correlation,
    register_bspline_ffd,
    register_demons,
    register_mattes_mi,
    register_syn,
  };
}
