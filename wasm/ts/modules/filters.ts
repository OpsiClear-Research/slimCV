import { isOptionsObject } from '../helpers.js';
import {
  NDArray,
  allocTypedArray,
  asNDArray,
  callRawArrayOp,
  codeToDType,
  dtypeToCode,
  inferDType,
  readOutputArray,
  readOutputArrayList,
  toVecDouble,
  toVecInt,
  toVecString,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
} from '../ndarray.js';
import { AnyTypedArray, BorderMode, DTypeName, SlimCVWasmModule } from '../types.js';

export type ArrayLikeInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export type AnisotropicDiffusionMethod = 'pm_g1' | 'g1' | 'pm_g2' | 'g2' | 'ced' | 'weickert';
export type AnisotropicDiffusionScheme = 'aos' | 'explicit';
export type DomainTransformMode = 'rf' | 'nc' | 'ic';

export interface AnisotropicDiffusionOptions {
  method?: AnisotropicDiffusionMethod;
  kappa?: number;
  num_iter?: number;
  tau?: number;
  sigma?: number;
  rho?: number;
  scheme?: AnisotropicDiffusionScheme;
}

export interface DomainTransformOptions {
  sigma_s?: number;
  sigma_r?: number;
  num_iter?: number;
  mode?: DomainTransformMode;
  guide?: ArrayLikeInput | null;
}

export interface SteerablePyramidOptions {
  num_scales?: number;
  num_orientations?: number;
  return_reconstructed?: boolean;
}

export interface SteerablePyramidResult {
  highpass: NDArray;
  bands: NDArray[][];
  lowpass: NDArray;
  reconstructed?: NDArray;
}

function expandAxisValues<T>(val: T | T[], ndim: number, name: string): T[] {
  if (Array.isArray(val)) {
    if (val.length !== ndim) {
      throw new Error(`${name} length (${val.length}) must equal ${ndim}`);
    }
    return [...val];
  }
  return new Array<T>(ndim).fill(val);
}

function resolveChannelAxis(axis: number, ndim: number): number {
  const resolved = axis < 0 ? ndim + axis : axis;
  if (resolved < 0 || resolved >= ndim) {
    throw new Error(`channel_axis ${axis} out of bounds for ${ndim}D array`);
  }
  return resolved;
}

function expandWithChannelAxis(
  val: number | number[],
  ndim: number,
  channelAxis: number | null | undefined,
  name: string,
): number[] {
  if (channelAxis === null || channelAxis === undefined) {
    return expandAxisValues(val, ndim, name);
  }
  const ca = resolveChannelAxis(channelAxis, ndim);
  const spatialDim = ndim - 1;
  const spatial = Array.isArray(val)
    ? val.length === ndim
      ? [...val]
      : expandAxisValues(val, spatialDim, name)
    : new Array<number>(spatialDim).fill(val);
  if (spatial.length === ndim) {
    return spatial;
  }
  spatial.splice(ca, 0, 0);
  return spatial;
}

function normalizeSigmasArg(sigmas: number | number[] | Iterable<number> | null | undefined): number[] {
  if (sigmas === null || sigmas === undefined) {
    return [1, 3, 5, 7, 9];
  }
  if (typeof sigmas === 'number') {
    return [sigmas];
  }
  return Array.from(sigmas);
}

function resolveSigmasFromRange(
  sigmas: number | number[] | Iterable<number> | null | undefined,
  scaleRange: [number, number] | null | undefined,
  scaleStep: number | null | undefined,
): number[] {
  if (scaleRange !== null && scaleRange !== undefined && scaleStep !== null && scaleStep !== undefined) {
    const [start, stop] = scaleRange;
    if (scaleStep === 0) {
      throw new Error('scale_step cannot be zero');
    }
    const out: number[] = [];
    if (scaleStep > 0) {
      for (let v = start; v < stop; v += scaleStep) out.push(v);
    } else {
      for (let v = start; v > stop; v += scaleStep) out.push(v);
    }
    return out;
  }
  return normalizeSigmasArg(sigmas);
}

type RankTarget = NDArray | DTypeName | null;
type RankArgument<Extra = object> = RankTarget | (Extra & {
  out?: RankTarget;
  mask?: ArrayLikeInput | null;
  shift_x?: number;
  shift_y?: number;
});

function checkRankLayout(arr: NDArray): void {
  const { shape, strides, data, dtype } = arr;
  let size = 1;
  for (let axis = shape.length - 1; axis >= 0; --axis) {
    if (!Number.isSafeInteger(shape[axis]) || shape[axis] <= 0 || strides[axis] !== size) {
      throw new RangeError('Rank arrays must be nonempty and contiguous');
    }
    size *= shape[axis];
  }
  const storage = dtype === 'bool' ? 'uint8' : dtype === 'complex64' ? 'float32' :
    dtype === 'complex128' ? 'float64' : dtype;
  const components = dtype === 'complex64' || dtype === 'complex128' ? 2 : 1;
  if (strides.length !== shape.length || inferDType(data) !== storage ||
      data.length !== size * components || data.byteLength > 0x7fffffff) {
    throw new RangeError('Rank array storage must match its shape and dtype');
  }
}

function rankOverlaps(out: NDArray, input: ArrayLikeInput | null): boolean {
  if (input == null || Array.isArray(input)) return false;
  const src = ArrayBuffer.isView(input) ? input : input.data;
  const dst = out.data;
  return src.buffer === dst.buffer && src.byteOffset < dst.byteOffset + dst.byteLength &&
    dst.byteOffset < src.byteOffset + src.byteLength;
}

const DEFAULT_RANK_FOOTPRINTS = new Map<number, NDArray>();

function defaultRankFootprint(ndim: number): NDArray {
  let fp = DEFAULT_RANK_FOOTPRINTS.get(ndim);
  if (fp === undefined) {
    fp = NDArray.ones(new Array<number>(ndim).fill(3), 'bool');
    DEFAULT_RANK_FOOTPRINTS.set(ndim, fp);
  }
  return fp;
}

// ---------------------------------------------------------------------------
// FFT & LPIFilter2D helpers
// ---------------------------------------------------------------------------

function fftR2C(mod: SlimCVWasmModule, arr: NDArray, axes: number[], workers: number): NDArray {
  return withInputBuffer(mod, arr, (ptr, dt, sh) => {
    const axesVec = toVecInt(mod, axes);
    try {
      return readOutputArray(mod, mod.filters_fft_r2c(ptr, dt, sh, axesVec, workers));
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      axesVec.delete();
    }
  });
}

function fftC2R(
  mod: SlimCVWasmModule,
  spectrum: NDArray,
  realShape: number[],
  axes: number[],
  workers: number,
): NDArray {
  return withInputBuffer(mod, spectrum, (ptr, dt, sh) => {
    const realShVec = toVecDouble(mod, realShape);
    const axesVec = toVecInt(mod, axes);
    try {
      return readOutputArray(mod, mod.filters_fft_c2r(ptr, dt, sh, realShVec, axesVec, workers));
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      realShVec.delete();
      axesVec.delete();
    }
  });
}

function fftC2C(
  mod: SlimCVWasmModule,
  arr: NDArray,
  axes: number[],
  forward: boolean,
  workers: number,
): NDArray {
  return withInputBuffer(mod, arr, (ptr, dt, sh) => {
    const axesVec = toVecInt(mod, axes);
    try {
      return readOutputArray(mod, mod.filters_fft_c2c(ptr, dt, sh, axesVec, forward, workers));
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      axesVec.delete();
    }
  });
}

function supportedLpiFloatDType(dt: DTypeName): 'float32' | 'float64' {
  if (dt === 'complex64' || dt === 'complex128') {
    throw new Error('complex valued input is not supported');
  }
  return dt === 'float32' ? 'float32' : 'float64';
}

function check2D(input: ArrayLikeInput, name: string): NDArray {
  const arr = asNDArray(input);
  if (arr.size === 0) {
    throw new Error(`The parameter \`${name}\` cannot be an empty array`);
  }
  if (arr.ndim !== 2) {
    throw new Error(`The parameter \`${name}\` must be a 2-dimensional array`);
  }
  return arr;
}

function pad2DZero(arr: NDArray, targetShape: [number, number]): NDArray {
  const [th, tw] = targetShape;
  const [sh, sw] = arr.shape;
  const isComplex = arr.dtype === 'complex64' || arr.dtype === 'complex128';
  const outDt: DTypeName = isComplex
    ? arr.dtype
    : arr.dtype === 'float32'
      ? 'float32'
      : 'float64';
  const out = NDArray.zeros([th, tw], outDt);
  const mult = isComplex ? 2 : 1;
  const srcArr = arr.dtype === outDt ? arr : arr.astype(outDt);
  const src = srcArr.data as Float32Array | Float64Array;
  const dst = out.data as Float32Array | Float64Array;
  const copyRows = Math.min(sh, th);
  const copyCols = Math.min(sw, tw);
  for (let r = 0; r < copyRows; ++r) {
    const sOff = r * sw * mult;
    const dOff = r * tw * mult;
    dst.set(src.subarray(sOff, sOff + copyCols * mult), dOff);
  }
  return out;
}

function ifftshift2D(arr: NDArray): NDArray {
  const [rows, cols] = arr.shape;
  const row = Math.floor(rows / 2);
  const col = Math.floor(cols / 2);
  const top = rows - row;
  const left = cols - col;
  const isComplex = arr.dtype === 'complex64' || arr.dtype === 'complex128';
  const mult = isComplex ? 2 : 1;
  const out = NDArray.zeros([rows, cols], arr.dtype);
  const src = arr.data as any;
  const dst = out.data as any;
  for (let r = 0; r < rows; ++r) {
    const sr = r < top ? r + row : r - top;
    for (let c = 0; c < cols; ++c) {
      const sc = c < left ? c + col : c - left;
      const dIdx = (r * cols + c) * mult;
      const sIdx = (sr * cols + sc) * mult;
      dst[dIdx] = src[sIdx];
      if (mult === 2) dst[dIdx + 1] = src[sIdx + 1];
    }
  }
  return out;
}

function centerCrop2D(arr: NDArray, oshape: [number, number]): NDArray {
  const [rows, cols] = oshape;
  const [inRows, inCols] = arr.shape;
  const r0 = Math.floor((inRows - rows) / 2);
  const c0 = Math.floor((inCols - cols) / 2);
  const isComplex = arr.dtype === 'complex64' || arr.dtype === 'complex128';
  const mult = isComplex ? 2 : 1;
  const out = NDArray.zeros([rows, cols], arr.dtype);
  const src = arr.data as any;
  const dst = out.data as any;
  for (let r = 0; r < rows; ++r) {
    const sOff = ((r0 + r) * inCols + c0) * mult;
    const dOff = r * cols * mult;
    dst.set(src.subarray(sOff, sOff + cols * mult), dOff);
  }
  return out;
}

function complexMagnitude2D(arr: NDArray): NDArray {
  if (arr.dtype !== 'complex64' && arr.dtype !== 'complex128') {
    const realDt: DTypeName = arr.dtype === 'float32' ? 'float32' : 'float64';
    const out = NDArray.zeros(arr.shape, realDt);
    const src = arr.data as any;
    const dst = out.data as any;
    for (let i = 0; i < arr.size; ++i) dst[i] = Math.abs(Number(src[i]));
    return out;
  }
  const realDt: DTypeName = arr.dtype === 'complex64' ? 'float32' : 'float64';
  const out = NDArray.zeros(arr.shape, realDt);
  const src = arr.data as Float32Array | Float64Array;
  const dst = out.data as Float32Array | Float64Array;
  for (let i = 0; i < arr.size; ++i) {
    dst[i] = Math.hypot(src[2 * i], src[2 * i + 1]);
  }
  return out;
}

function complexMultiply(a: NDArray, b: NDArray): NDArray {
  const useF64 = a.dtype === 'complex128' || b.dtype === 'complex128' || a.dtype === 'float64' || b.dtype === 'float64';
  const outDt: DTypeName = useF64 ? 'complex128' : 'complex64';
  const ca = a.dtype === outDt ? a : toComplex(a, outDt);
  const cb = b.dtype === outDt ? b : toComplex(b, outDt);
  const out = NDArray.zeros(ca.shape, outDt);
  const da = ca.data as Float32Array | Float64Array;
  const db = cb.data as Float32Array | Float64Array;
  const dst = out.data as Float32Array | Float64Array;
  for (let i = 0; i < ca.size; ++i) {
    const ar = da[2 * i];
    const ai = da[2 * i + 1];
    const br = db[2 * i];
    const bi = db[2 * i + 1];
    dst[2 * i] = ar * br - ai * bi;
    dst[2 * i + 1] = ar * bi + ai * br;
  }
  return out;
}

function toComplex(arr: NDArray, targetDt: 'complex64' | 'complex128'): NDArray {
  const out = NDArray.zeros(arr.shape, targetDt);
  const dst = out.data as Float32Array | Float64Array;
  if (arr.dtype === 'complex64' || arr.dtype === 'complex128') {
    const src = arr.data as Float32Array | Float64Array;
    for (let i = 0; i < arr.size * 2; ++i) dst[i] = src[i];
  } else {
    const src = arr.data as any;
    for (let i = 0; i < arr.size; ++i) {
      dst[2 * i] = Number(src[i]);
      dst[2 * i + 1] = 0;
    }
  }
  return out;
}

function lpiCoordinates(dshape: [number, number], evenOffset: [number, number], dt: 'float32' | 'float64'): [NDArray, NDArray] {
  const [rows, cols] = dshape;
  const n = rows * cols;
  const rArr = allocTypedArray(dt, n) as Float32Array | Float64Array;
  const cArr = allocTypedArray(dt, n) as Float32Array | Float64Array;
  const rShift = evenOffset[0] - (rows - 1) / 2.0;
  const cShift = evenOffset[1] - (cols - 1) / 2.0;
  for (let r = 0; r < rows; ++r) {
    const rv = r + rShift;
    for (let c = 0; c < cols; ++c) {
      const idx = r * cols + c;
      rArr[idx] = rv;
      cArr[idx] = c + cShift;
    }
  }
  return [new NDArray(rArr, [n], dt), new NDArray(cArr, [n], dt)];
}

// ---------------------------------------------------------------------------
// Window generation (matching scipy.signal.windows.get_window(..., fftbins=False))
// ---------------------------------------------------------------------------

function besselI0(x: number): number {
  const ax = Math.abs(x);
  if (ax < 3.75) {
    const y = (x / 3.75) * (x / 3.75);
    return (
      1.0 +
      y *
        (3.5156229 +
          y * (3.0899424 + y * (1.2067492 + y * (0.2659732 + y * (0.0360768 + y * 0.0045813)))))
    );
  }
  const y = 3.75 / ax;
  return (
    (Math.exp(ax) / Math.sqrt(ax)) *
    (0.39894228 +
      y *
        (0.01328592 +
          y *
            (0.00225319 +
              y *
                (-0.00157565 +
                  y * (0.00916281 + y * (-0.02057706 + y * (0.02635537 + y * (-0.01647633 + y * 0.00392377))))))))
  );
}

function chebPoly(n: number, x: number): number {
  if (Math.abs(x) <= 1.0) return Math.cos(n * Math.acos(x));
  if (x > 1.0) return Math.cosh(n * Math.acosh(x));
  return (n % 2 === 0 ? 1 : -1) * Math.cosh(n * Math.acosh(-x));
}

function getWindow1D(windowType: string | [string, ...any[]], nx: number, fftbins = false): Float64Array {
  if (nx < 0 || !Number.isInteger(nx)) {
    throw new Error('Window length must be a nonnegative integer');
  }
  if (nx === 0) return new Float64Array(0);
  if (nx === 1) return new Float64Array([1.0]);

  let name: string;
  let params: any[] = [];
  if (Array.isArray(windowType)) {
    name = String(windowType[0]).toLowerCase();
    params = windowType.slice(1);
  } else {
    name = String(windowType).toLowerCase();
  }

  const M = fftbins ? nx + 1 : nx;
  const out = new Float64Array(nx);
  const denom = M - 1;

  const generalCosine = (a: number[]) => {
    for (let i = 0; i < nx; ++i) {
      const fac = -Math.PI + (2 * Math.PI * i) / denom;
      let val = 0;
      for (let k = 0; k < a.length; ++k) {
        val += a[k] * Math.cos(k * fac);
      }
      out[i] = val;
    }
  };

  switch (name) {
    case 'boxcar':
    case 'rectangular':
    case 'rect':
      out.fill(1.0);
      return out;

    case 'triang':
      for (let i = 0; i < nx; ++i) {
        const n = i + 1;
        out[i] = M % 2 === 1
          ? n <= (M + 1) / 2
            ? (2 * n) / (M + 1)
            : (2 * (M + 1 - n)) / (M + 1)
          : n <= M / 2
            ? (2 * n - 1) / M
            : (2 * (M - n) + 1) / M;
      }
      return out;

    case 'bartlett':
    case 'bart':
      for (let i = 0; i < nx; ++i) {
        out[i] = 1.0 - Math.abs((2.0 * i - denom) / denom);
      }
      return out;

    case 'hann':
    case 'hanning':
    case 'han':
      generalCosine([0.5, 0.5]);
      return out;

    case 'hamming':
    case 'hamm':
    case 'ham':
      generalCosine([0.54, 0.46]);
      return out;

    case 'blackman':
    case 'black':
      generalCosine([0.42, 0.5, 0.08]);
      return out;

    case 'blackmanharris':
    case 'blackharr':
      generalCosine([0.35875, 0.48829, 0.14128, 0.01168]);
      return out;

    case 'nuttall':
    case 'nutl':
      generalCosine([0.3635819, 0.4891775, 0.1365995, 0.0106411]);
      return out;

    case 'flattop':
    case 'flat':
    case 'flt':
      generalCosine([0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368]);
      return out;

    case 'barthann':
    case 'brthan':
      for (let i = 0; i < nx; ++i) {
        const fac = Math.abs(i / denom - 0.5);
        out[i] = 0.62 - 0.48 * fac + 0.38 * Math.cos(2 * Math.PI * fac);
      }
      return out;

    case 'cosine':
      for (let i = 0; i < nx; ++i) {
        out[i] = Math.sin((Math.PI / M) * (i + 0.5));
      }
      return out;

    case 'lanczos':
    case 'sinc':
      for (let i = 0; i < nx; ++i) {
        const x = (2.0 * i) / denom - 1.0;
        out[i] = x === 0 ? 1.0 : Math.sin(Math.PI * x) / (Math.PI * x);
      }
      return out;

    case 'parzen':
    case 'parz': {
      const half = denom / 2.0;
      for (let i = 0; i < nx; ++i) {
        const n = i - half;
        const an = Math.abs(n);
        if (an <= M / 4.0) {
          const r = an / (M / 2.0);
          out[i] = 1.0 - 6.0 * r * r + 6.0 * r * r * r;
        } else {
          const r = 1.0 - an / (M / 2.0);
          out[i] = 2.0 * r * r * r;
        }
      }
      return out;
    }

    case 'bohman':
    case 'bohm':
      for (let i = 0; i < nx; ++i) {
        const fac = Math.abs((2.0 * i) / denom - 1.0);
        out[i] = i === 0 || i === M - 1 ? 0.0 : (1.0 - fac) * Math.cos(Math.PI * fac) + Math.sin(Math.PI * fac) / Math.PI;
      }
      return out;

    case 'tukey': {
      const alpha = params.length > 0 ? Number(params[0]) : 0.5;
      if (alpha <= 0) {
        out.fill(1.0);
        return out;
      }
      if (alpha >= 1) {
        generalCosine([0.5, 0.5]);
        return out;
      }
      const width = Math.floor((alpha * denom) / 2.0);
      for (let i = 0; i < nx; ++i) {
        if (i < width + 1) {
          out[i] = 0.5 * (1.0 + Math.cos(Math.PI * (-1.0 + (2.0 * i) / (alpha * denom))));
        } else if (i < M - width - 1) {
          out[i] = 1.0;
        } else {
          out[i] = 0.5 * (1.0 + Math.cos(Math.PI * (-2.0 / alpha + 1.0 + (2.0 * i) / (alpha * denom))));
        }
      }
      return out;
    }

    case 'kaiser':
    case 'ksr': {
      const beta = params.length > 0 ? Number(params[0]) : 0.0;
      const alpha = denom / 2.0;
      const i0Beta = besselI0(beta);
      for (let i = 0; i < nx; ++i) {
        const ratio = (i - alpha) / alpha;
        const arg = Math.max(0, 1.0 - ratio * ratio);
        out[i] = besselI0(beta * Math.sqrt(arg)) / i0Beta;
      }
      return out;
    }

    case 'gaussian':
    case 'gauss': {
      if (params.length < 1) throw new Error('gaussian window requires std parameter');
      const std = Number(params[0]);
      for (let i = 0; i < nx; ++i) {
        const n = i - denom / 2.0;
        out[i] = Math.exp(-0.5 * (n / std) * (n / std));
      }
      return out;
    }

    case 'general_gaussian':
    case 'general_gauss': {
      if (params.length < 2) throw new Error('general_gaussian window requires p and sig parameters');
      const p = Number(params[0]);
      const sig = Number(params[1]);
      for (let i = 0; i < nx; ++i) {
        const n = i - denom / 2.0;
        out[i] = Math.exp(-0.5 * Math.pow(Math.abs(n / sig), 2 * p));
      }
      return out;
    }

    case 'exponential':
    case 'exp': {
      const center = params.length >= 1 && params[0] !== null ? Number(params[0]) : denom / 2.0;
      const tau = params.length >= 2 ? Number(params[1]) : 1.0;
      for (let i = 0; i < nx; ++i) {
        out[i] = Math.exp(-Math.abs(i - center) / tau);
      }
      return out;
    }

    case 'chebwin':
    case 'cheb': {
      if (params.length < 1) throw new Error('chebwin requires attenuation parameter');
      const at = Number(params[0]);
      const order = M - 1;
      const beta = Math.cosh((1.0 / order) * Math.acosh(Math.pow(10.0, Math.abs(at) / 20.0)));
      const p = new Float64Array(M);
      for (let k = 0; k < M; ++k) {
        const x = beta * Math.cos((Math.PI * k) / M);
        p[k] = chebPoly(order, x);
      }
      const half = Math.floor(M / 2);
      const isEven = M % 2 === 0;
      const w = new Float64Array(M);
      let maxW = 0;
      for (let n = 0; n < M; ++n) {
        let sum = p[0];
        if (isEven) {
          for (let k = 1; k < half; ++k) {
            sum += 2.0 * p[k] * Math.cos((2.0 * Math.PI * k * (n - order / 2.0)) / M);
          }
          w[n] = sum;
        } else {
          for (let k = 1; k <= half; ++k) {
            sum += 2.0 * p[k] * Math.cos((2.0 * Math.PI * k * (n - order / 2.0)) / M);
          }
          w[n] = sum;
        }
        if (Math.abs(w[n]) > maxW) maxW = Math.abs(w[n]);
      }
      for (let i = 0; i < nx; ++i) out[i] = w[i] / maxW;
      return out;
    }

    case 'taylor': {
      const nbar = params.length >= 1 ? Number(params[0]) : 4;
      const sll = params.length >= 2 ? Number(params[1]) : 30;
      const norm = params.length >= 3 ? Boolean(params[2]) : true;
      const B = Math.pow(10.0, sll / 20.0);
      const A = Math.acosh(B) / Math.PI;
      const s2 = (nbar * nbar) / (A * A + (nbar - 0.5) * (nbar - 0.5));
      const Fm = new Float64Array(nbar - 1);
      for (let m = 1; m < nbar; ++m) {
        let num = 1.0;
        let den = 1.0;
        for (let n = 1; n < nbar; ++n) {
          num *= 1.0 - (m * m) / (s2 * (A * A + (n - 0.5) * (n - 0.5)));
          if (n !== m) den *= 1.0 - (m * m) / (n * n);
        }
        Fm[m - 1] = ((m % 2 === 1 ? 1.0 : -1.0) * num) / (2.0 * den);
      }
      const evalAt = (xi: number) => {
        let val = 1.0;
        for (let m = 1; m < nbar; ++m) {
          val += 2.0 * Fm[m - 1] * Math.cos((2.0 * Math.PI * m * (xi - M / 2.0 + 0.5)) / M);
        }
        return val;
      };
      const scale = norm ? 1.0 / evalAt((M - 1) / 2.0) : 1.0;
      for (let i = 0; i < nx; ++i) out[i] = evalAt(i) * scale;
      return out;
    }

    default:
      throw new Error(`Unknown window type: ${name}`);
  }
}

function edgePadND(arr: NDArray, pad: number): NDArray {
  if (pad === 0) return arr;
  const ndim = arr.ndim;
  const newShape = arr.shape.map((s) => s + 2 * pad);
  const out = NDArray.zeros(newShape, arr.dtype);
  const mult = arr.dtype === 'complex64' || arr.dtype === 'complex128' ? 2 : 1;
  const src = arr.data as any;
  const dst = out.data as any;
  const total = out.size;
  const coord = new Array<number>(ndim).fill(0);
  for (let i = 0; i < total; ++i) {
    let sIdx = 0;
    for (let d = 0; d < ndim; ++d) {
      const c = Math.max(0, Math.min(arr.shape[d] - 1, coord[d] - pad));
      sIdx += c * arr.strides[d];
    }
    if (mult === 1) {
      dst[i] = src[sIdx];
    } else {
      dst[2 * i] = src[2 * sIdx];
      dst[2 * i + 1] = src[2 * sIdx + 1];
    }
    for (let d = ndim - 1; d >= 0; --d) {
      if (++coord[d] < newShape[d]) break;
      coord[d] = 0;
    }
  }
  return out;
}

function cropCenterND(arr: NDArray, pad: number, targetShape: number[]): NDArray {
  if (pad === 0) return arr;
  const ndim = arr.ndim;
  const out = NDArray.zeros(targetShape, arr.dtype);
  const src = arr.data as any;
  const dst = out.data as any;
  const total = out.size;
  const coord = new Array<number>(ndim).fill(0);
  for (let i = 0; i < total; ++i) {
    let sIdx = 0;
    for (let d = 0; d < ndim; ++d) {
      sIdx += (coord[d] + pad) * arr.strides[d];
    }
    dst[i] = src[sIdx];
    for (let d = ndim - 1; d >= 0; --d) {
      if (++coord[d] < targetShape[d]) break;
      coord[d] = 0;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Module factory
// ---------------------------------------------------------------------------

export function createFiltersModule(mod: SlimCVWasmModule) {
  const gaussianDoubleVectors = new Map<number, ReturnType<typeof toVecDouble>[]>();
  const gaussianStringVectors = new Map<number, ReturnType<typeof toVecString>[]>();

  function withGaussianVector<
    T extends number | string,
    V extends {
      resize(length: number, fill: T): void;
      set(index: number, value: T): void;
      delete(): void;
    },
    R,
  >(
    values: readonly T[],
    pool: Map<number, V[]>,
    create: () => V,
    fill: T,
    createUnpooled: () => V,
    use: (vector: V) => R,
  ): R {
    const length = values.length;
    if (length > 8) {
      const vector = createUnpooled();
      try {
        return use(vector);
      } finally {
        vector.delete();
      }
    }

    let cached = pool.get(length);
    if (!cached) {
      cached = [];
      pool.set(length, cached);
    }

    const reused = cached.pop();
    const vector = reused ?? create();
    let populated = false;
    try {
      if (!reused) {
        vector.resize(length, fill);
      }
      for (let i = 0; i < length; ++i) {
        vector.set(i, values[i]);
      }
      populated = true;
      return use(vector);
    } finally {
      if (populated && cached.length < 16) {
        cached.push(vector);
      } else {
        vector.delete();
      }
    }
  }

  function readOutputIntoOut(wasmArr: any, out: NDArray): NDArray {
    try {
      const dt = codeToDType(wasmArr.dtypeCode());
      let shape: number[];
      if (typeof wasmArr.shapeAt === 'function') {
        const ndim = wasmArr.ndim();
        shape = new Array<number>(ndim);
        for (let i = 0; i < ndim; ++i) {
          shape[i] = wasmArr.shapeAt(i);
        }
      } else {
        const shapeVec = wasmArr.shapeJs();
        shape = [];
        try {
          for (let i = 0; i < shapeVec.size(); ++i) shape.push(shapeVec.get(i));
        } finally {
          shapeVec.delete();
        }
      }

      if (shape.length !== out.shape.length || shape.some((d, i) => d !== out.shape[i])) {
        throw new Error(`output shape [${out.shape.join(', ')}] does not match expected [${shape.join(', ')}]`);
      }

      const numel = wasmArr.numel();
      const byteLen = wasmArr.byteLength();
      const ptr = wasmArr.dataPtr();
      if (dt === out.dtype) {
        if (byteLen > 0 && ptr) {
          const dstBytes = new Uint8Array(out.data.buffer, out.data.byteOffset, out.data.byteLength);
          dstBytes.set(mod.HEAPU8.subarray(ptr, ptr + byteLen));
        }
        return out;
      }

      const tmpBuf = allocTypedArray(dt, numel);
      if (byteLen > 0 && ptr) {
        const dstBytes = new Uint8Array(tmpBuf.buffer, tmpBuf.byteOffset, tmpBuf.byteLength);
        dstBytes.set(mod.HEAPU8.subarray(ptr, ptr + byteLen));
      }
      const converted = new NDArray(tmpBuf, shape, dt).astype(out.dtype);
      (out.data as any).set(converted.data as any);
      return out;
    } finally {
      wasmArr.delete();
    }
  }

  // -------------------------------------------------------------------------
  // LPIFilter2D & LPI operations
  // -------------------------------------------------------------------------
  class LPIFilter2D {
    impulse_response!: (r: NDArray, c: NDArray, params: Record<string, any>) => ArrayLikeInput;
    filter_params!: Record<string, any>;
    _cache: NDArray | null = null;

    constructor(
      impulse_response: (r: NDArray, c: NDArray, params: Record<string, any>) => ArrayLikeInput,
      filter_params: Record<string, any> = {},
    ) {
      if (typeof impulse_response !== 'function') {
        throw new Error('Impulse response must be a callable.');
      }
      const self = this;
      const callable = function (data: ArrayLikeInput): NDArray {
        return callable.call(data);
      } as unknown as LPIFilter2D;
      Object.setPrototypeOf(callable, new.target.prototype);
      callable.impulse_response = impulse_response;
      callable.filter_params = { ...filter_params };
      callable._cache = null;
      void self;
      return callable;
    }

    _prepare_spectra(
      data: ArrayLikeInput,
      half = false,
      forward = false,
    ): [NDArray, NDArray, [number, number] | null] {
      const arrIn = asNDArray(data);
      const floatDt = supportedLpiFloatDType(arrIn.dtype);
      const arr = arrIn.dtype === floatDt ? arrIn : arrIn.astype(floatDt);

      const dshape: [number, number] = [arr.shape[0], arr.shape[1]];
      const evenOffset: [number, number] = [dshape[0] % 2 === 0 ? 1 : 0, dshape[1] % 2 === 0 ? 1 : 0];
      dshape[0] += evenOffset[0];
      dshape[1] += evenOffset[1];
      const oshape: [number, number] = [arr.shape[0] * 2 - 1, arr.shape[1] * 2 - 1];
      const workers = mod.getNumThreads();

      let F: NDArray;
      if (half || this._cache === null || this._cache.shape[0] !== oshape[0] || this._cache.shape[1] !== oshape[1]) {
        const [rr, cc] = lpiCoordinates(dshape, evenOffset, floatDt);
        const fRaw = this.impulse_response(rr, cc, this.filter_params);
        let f = asNDArray(fRaw).reshape(...dshape);
        const fIsReal = f.dtype !== 'complex64' && f.dtype !== 'complex128';
        if (half && fIsReal) {
          let shape: [number, number] = [oshape[0], oshape[1]];
          if (forward) {
            shape = [
              shape[0] >= 7 && (shape[0] & (shape[0] + 1)) === 0 ? shape[0] + 1 : shape[0],
              shape[1] >= 7 && (shape[1] & (shape[1] + 1)) === 0 ? shape[1] + 1 : shape[1],
            ];
          }
          const Fspec = fftR2C(mod, pad2DZero(f, shape), [0, 1], workers);
          const Gspec = fftR2C(mod, pad2DZero(arr, shape), [0, 1], workers);
          return [Fspec, Gspec, shape];
        }
        f = pad2DZero(f, oshape);
        F = fftC2C(mod, f, [0, 1], true, workers);
        this._cache = F;
      } else {
        F = this._cache;
      }

      const G = fftC2C(mod, pad2DZero(arr, oshape), [0, 1], true, workers);
      return [F, G, null];
    }

    _prepare(data: ArrayLikeInput): [NDArray, NDArray] {
      const [F, G] = this._prepare_spectra(data, false, false);
      return [F, G];
    }

    call(data: ArrayLikeInput): NDArray {
      const arr = check2D(data, 'data');
      const [F, G] = this._prepare(arr);
      const prod = complexMultiply(F, G);
      const inv = fftC2C(mod, prod, [0, 1], false, mod.getNumThreads());
      return complexMagnitude2D(centerCrop2D(inv, [arr.shape[0], arr.shape[1]]));
    }
  }

  function filter_forward(
    data: ArrayLikeInput,
    impulse_response: ((r: NDArray, c: NDArray, params: Record<string, any>) => ArrayLikeInput) | null = null,
    filter_params: Record<string, any> | null = null,
    predefined_filter: LPIFilter2D | ((d: ArrayLikeInput) => NDArray) | null = null,
  ): NDArray {
    const arr = check2D(data, 'data');
    if (predefined_filter !== null && predefined_filter !== undefined) {
      return typeof predefined_filter === 'function'
        ? predefined_filter(arr)
        : predefined_filter.call(arr);
    }
    if (!impulse_response) {
      throw new Error('impulse_response or predefined_filter must be provided');
    }
    const filt = new LPIFilter2D(impulse_response, filter_params ?? {});
    const [F, G, shape] = filt._prepare_spectra(arr, true, true);
    const prod = complexMultiply(F, G);
    const workers = mod.getNumThreads();
    const spatial = shape === null
      ? fftC2C(mod, prod, [0, 1], false, workers)
      : fftC2R(mod, prod, shape, [0, 1], workers);
    const [rows, cols] = arr.shape;
    const osh: [number, number] = [2 * rows - 1, 2 * cols - 1];
    let croppedSpatial = spatial;
    if (spatial.shape[0] !== osh[0] || spatial.shape[1] !== osh[1]) {
      const sub = NDArray.zeros(osh, spatial.dtype);
      const mult = spatial.dtype === 'complex64' || spatial.dtype === 'complex128' ? 2 : 1;
      const src = spatial.data as any;
      const dst = sub.data as any;
      for (let r = 0; r < osh[0]; ++r) {
        const sOff = r * spatial.shape[1] * mult;
        const dOff = r * osh[1] * mult;
        dst.set(src.subarray(sOff, sOff + osh[1] * mult), dOff);
      }
      croppedSpatial = sub;
    }
    return complexMagnitude2D(centerCrop2D(croppedSpatial, [rows, cols]));
  }

  function filter_inverse(
    data: ArrayLikeInput,
    impulse_response: ((r: NDArray, c: NDArray, params: Record<string, any>) => ArrayLikeInput) | null = null,
    filter_params: Record<string, any> | null = null,
    max_gain = 2,
    predefined_filter: LPIFilter2D | null = null,
  ): NDArray {
    const arr = check2D(data, 'data');
    let F: NDArray;
    let G: NDArray;
    let shape: [number, number] | null = null;
    if (predefined_filter === null || predefined_filter === undefined) {
      if (!impulse_response) {
        throw new Error('impulse_response or predefined_filter must be provided');
      }
      const filt = new LPIFilter2D(impulse_response, filter_params ?? {});
      [F, G, shape] = filt._prepare_spectra(arr, typeof max_gain === 'number', false);
    } else {
      [F, G] = predefined_filter._prepare(arr);
    }

    const useF64 = F.dtype === 'complex128' || G.dtype === 'complex128';
    const cDt: 'complex64' | 'complex128' = useF64 ? 'complex128' : 'complex64';
    const eps = useF64 ? 2.220446049250313e-16 : 1.1920928955078125e-7;
    const Fc = toComplex(F, cDt);
    const fData = Fc.data as Float32Array | Float64Array;
    const invF = NDArray.zeros(Fc.shape, cDt);
    const invData = invF.data as Float32Array | Float64Array;

    for (let i = 0; i < Fc.size; ++i) {
      let re = fData[2 * i];
      let im = fData[2 * i + 1];
      let mag = Math.hypot(re, im);
      if (mag < eps) {
        // sign(z) * eps for complex
        if (mag === 0) {
          re = 0;
          im = 0;
        } else {
          re = (re / mag) * eps;
          im = (im / mag) * eps;
        }
        mag = eps;
      }
      // 1 / F = conj(F) / |F|^2
      const denom = re * re + im * im;
      let ire = denom === 0 ? Infinity : re / denom;
      let iim = denom === 0 ? 0 : -im / denom;
      const imag = Math.hypot(ire, iim);
      if (imag > max_gain) {
        ire = (ire / imag) * max_gain;
        iim = (iim / imag) * max_gain;
      }
      invData[2 * i] = ire;
      invData[2 * i + 1] = iim;
    }

    const prod = complexMultiply(G, invF);
    const workers = mod.getNumThreads();
    const spatial = shape === null
      ? fftC2C(mod, prod, [0, 1], false, workers)
      : fftC2R(mod, prod, shape, [0, 1], workers);
    const shifted = ifftshift2D(spatial);
    return complexMagnitude2D(centerCrop2D(shifted, [arr.shape[0], arr.shape[1]]));
  }

  function wiener(
    data: ArrayLikeInput,
    impulse_response: ((r: NDArray, c: NDArray, params: Record<string, any>) => ArrayLikeInput) | null = null,
    filter_params: Record<string, any> | null = null,
    K: number | ArrayLikeInput = 0.25,
    predefined_filter: LPIFilter2D | null = null,
  ): NDArray {
    const arr = check2D(data, 'data');
    const isScalarK = typeof K === 'number';
    let Karr: NDArray | null = null;
    if (!isScalarK) {
      Karr = check2D(K, 'K');
    }
    let F: NDArray;
    let G: NDArray;
    let shape: [number, number] | null = null;
    if (predefined_filter === null || predefined_filter === undefined) {
      if (!impulse_response) {
        throw new Error('impulse_response or predefined_filter must be provided');
      }
      const filt = new LPIFilter2D(impulse_response, filter_params ?? {});
      [F, G, shape] = filt._prepare_spectra(arr, isScalarK, false);
    } else {
      [F, G] = predefined_filter._prepare(arr);
    }

    const useF64 = F.dtype === 'complex128' || G.dtype === 'complex128' || !isScalarK;
    const cDt: 'complex64' | 'complex128' = useF64 ? 'complex128' : 'complex64';
    const eps = useF64 ? 2.220446049250313e-16 : 1.1920928955078125e-7;
    const Fc = toComplex(F, cDt);
    const fData = Fc.data as Float32Array | Float64Array;
    const filtF = NDArray.zeros(Fc.shape, cDt);
    const filtData = filtF.data as Float32Array | Float64Array;
    const kVal = isScalarK ? Number(K) : 0;

    for (let i = 0; i < Fc.size; ++i) {
      let re = fData[2 * i];
      let im = fData[2 * i + 1];
      let mag = Math.hypot(re, im);
      if (mag < eps) {
        if (mag === 0) {
          re = 0;
          im = 0;
        } else {
          re = (re / mag) * eps;
          im = (im / mag) * eps;
        }
      }
      const magSq = re * re + im * im;
      const kv = isScalarK ? kVal : Number((Karr!.data as any)[i % Karr!.size]);
      const denom = magSq + kv;
      // (1 / F) * |F|^2 / (|F|^2 + K) = conj(F) / (|F|^2 + K)
      filtData[2 * i] = denom === 0 ? 0 : re / denom;
      filtData[2 * i + 1] = denom === 0 ? 0 : -im / denom;
    }

    const prod = complexMultiply(G, filtF);
    const workers = mod.getNumThreads();
    const spatial = shape === null
      ? fftC2C(mod, prod, [0, 1], false, workers)
      : fftC2R(mod, prod, shape, [0, 1], workers);
    const shifted = ifftshift2D(spatial);
    return complexMagnitude2D(centerCrop2D(shifted, [arr.shape[0], arr.shape[1]]));
  }

  // -------------------------------------------------------------------------
  // Butterworth
  // -------------------------------------------------------------------------
  function butterworth(
    image: ArrayLikeInput,
    cutoff_frequency_ratio = 0.005,
    high_pass = true,
    order = 2.0,
    channel_axis: number | null = null,
    squared_butterworth = true,
    npad = 0,
  ): NDArray {
    if (npad < 0) throw new Error('npad must be >= 0');
    if (cutoff_frequency_ratio < 0 || cutoff_frequency_ratio > 0.5) {
      throw new Error('cutoff_frequency_ratio should be in the range [0, 0.5]');
    }
    let arr = asNDArray(image);
    const origShape = [...arr.shape];
    if (npad > 0) {
      arr = edgePadND(arr, npad);
    }

    const ndim = arr.ndim;
    const isReal = arr.dtype !== 'complex64' && arr.dtype !== 'complex128';
    const maskDt: 'float32' | 'float64' =
      arr.dtype === 'float32' || arr.dtype === 'complex64' ? 'float32' : 'float64';

    const ca = channel_axis === null || channel_axis === undefined ? null : resolveChannelAxis(channel_axis, ndim);
    const axes: number[] = [];
    const fftShape: number[] = [];
    for (let d = 0; d < ndim; ++d) {
      if (d !== ca) {
        axes.push(d);
        fftShape.push(arr.shape[d]);
      }
    }
    if (fftShape.some((s) => s < 1)) {
      throw new Error(`invalid number of data points ([${fftShape.join(', ')}]) specified`);
    }

    // Build 1D squared frequency ranges for each transformed axis.
    const ranges: Float64Array[] = fftShape.map((d, idx) => {
      const start = -Math.floor((d - 1) / 2);
      const raw = new Float64Array(d);
      for (let i = 0; i < d; ++i) {
        const v = (start + i) / (d * cutoff_frequency_ratio);
        raw[i] = v * v;
      }
      const mid = Math.floor(d / 2);
      const shifted = new Float64Array(d);
      for (let i = 0; i < d - mid; ++i) shifted[i] = raw[mid + i];
      for (let i = 0; i < mid; ++i) shifted[d - mid + i] = raw[i];
      if (isReal && idx === fftShape.length - 1) {
        return shifted.subarray(0, Math.floor(d / 2) + 1);
      }
      return shifted;
    });

    const workers = mod.getNumThreads();
    const spectrum = isReal ? fftR2C(mod, arr, axes, workers) : fftC2C(mod, arr, axes, true, workers);
    const specData = spectrum.data as Float32Array | Float64Array;

    // Multiply spectrum in-place by broadcast Butterworth mask.
    const specShape = spectrum.shape;
    const coord = new Array<number>(ndim).fill(0);
    const total = spectrum.size;
    for (let i = 0; i < total; ++i) {
      let q2 = 0;
      let rIdx = 0;
      for (let d = 0; d < ndim; ++d) {
        if (d !== ca) {
          q2 += ranges[rIdx++][coord[d]];
        }
      }
      const q2c = maskDt === 'float32' ? Math.fround(q2) : q2;
      const q2Pow = order === 2.0 ? q2c * q2c : Math.pow(q2c, order);
      let w = 1.0 / (1.0 + q2Pow);
      if (high_pass) w *= q2Pow;
      if (!squared_butterworth) w = Math.sqrt(w);
      specData[2 * i] *= w;
      specData[2 * i + 1] *= w;
      for (let d = ndim - 1; d >= 0; --d) {
        if (++coord[d] < specShape[d]) break;
        coord[d] = 0;
      }
    }

    let out = isReal ? fftC2R(mod, spectrum, arr.shape, axes, workers) : fftC2C(mod, spectrum, axes, false, workers);
    if (npad > 0) {
      out = cropCenterND(out, npad, origShape);
    }
    return out;
  }

  // -------------------------------------------------------------------------
  // Window
  // -------------------------------------------------------------------------
  function window(
    window_type: string | [string, ...any[]],
    shape: number | number[],
    warp_kwargs: Record<string, any> | null = null,
  ): NDArray {
    const sh = Array.isArray(shape) ? shape.map((v) => Math.round(v)) : [Math.round(shape)];
    if (sh.length === 0) throw new Error('Number of dimensions must be greater than zero');
    if (sh.some((s) => s < 0)) throw new Error('invalid shape');
    const maxSize = Math.max(...sh);
    const w1d = getWindow1D(window_type, maxSize, false);
    const winArr = new NDArray(w1d, [w1d.length], 'float64');

    const total = sh.reduce((a, b) => a * b, 1);
    const coords = new Float32Array(total);
    const center = maxSize / 2.0 - 0.5;
    const ndim = sh.length;
    const coord = new Array<number>(ndim).fill(0);
    for (let i = 0; i < total; ++i) {
      let distSq = 0;
      for (let d = 0; d < ndim; ++d) {
        const g = coord[d] * (maxSize / sh[d]) - center;
        distSq += g * g;
      }
      coords[i] = Math.fround(Math.sqrt(distSq) + center);
      for (let d = ndim - 1; d >= 0; --d) {
        if (++coord[d] < sh[d]) break;
        coord[d] = 0;
      }
    }
    const coordsArr = new NDArray(coords, sh, 'float32');

    const wk = warp_kwargs ?? {};
    const order = wk.order ?? 1;
    const clip = wk.clip ?? true;
    const mode = wk.mode ?? 'constant';
    const cval = wk.cval ?? 0.0;
    const workers = mod.getNumThreads();

    const warped = withInputBuffer(mod, winArr, (wPtr, wDt, wSh) =>
      withInputBuffer(mod, coordsArr, (cPtr, cDt, cSh) => {
        try {
          return readOutputArray(mod, mod.filters_window_sample(wPtr, wDt, wSh, cPtr, cDt, cSh, order, workers));
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );

    if (clip && w1d.length > 0 && warped.size > 0) {
      let minVal = Infinity;
      let maxVal = -Infinity;
      for (let i = 0; i < w1d.length; ++i) {
        if (w1d[i] < minVal) minVal = w1d[i];
        if (w1d[i] > maxVal) maxVal = w1d[i];
      }
      const dst = warped.data as Float64Array;
      let wMin = Infinity;
      let wMax = -Infinity;
      for (let i = 0; i < dst.length; ++i) {
        if (dst[i] < wMin) wMin = dst[i];
        if (dst[i] > wMax) wMax = dst[i];
      }
      if (mode === 'constant' && !(minVal <= cval && cval <= maxVal) && wMin <= cval && cval <= wMax) {
        minVal = Math.min(minVal, cval);
        maxVal = Math.max(maxVal, cval);
      }
      for (let i = 0; i < dst.length; ++i) {
        if (dst[i] < minVal) dst[i] = minVal;
        else if (dst[i] > maxVal) dst[i] = maxVal;
      }
    }
    return warped;
  }

  // -------------------------------------------------------------------------
  // Gaussian family
  // -------------------------------------------------------------------------
  function gaussian(
    image: ArrayLikeInput,
    sigma: number | number[] = 1.0,
    mode: BorderMode | BorderMode[] = 'nearest',
    cval = 0,
    preserve_range = false,
    truncate = 4.0,
    channel_axis: number | null = null,
    out: NDArray | null = null,
  ): NDArray {
    if (isOptionsObject(sigma)) {
      const opts = sigma as Record<string, any>;
      return gaussian(
        image,
        opts.sigma ?? 1.0,
        opts.mode ?? 'nearest',
        opts.cval ?? 0,
        opts.preserve_range ?? false,
        opts.truncate ?? 4.0,
        opts.channel_axis ?? null,
        opts.out ?? null,
      );
    }
    const arr = asNDArray(image);
    const sigmas =
      channel_axis === null && typeof sigma === 'number' && arr.ndim === 2
        ? [sigma, sigma]
        : expandWithChannelAxis(sigma, arr.ndim, channel_axis, 'sigma');
    const modes =
      typeof mode === 'string' && arr.ndim === 2
        ? [mode, mode]
        : expandAxisValues(mode, arr.ndim, 'mode');
    const outDtCode = out ? dtypeToCode(out.dtype) : -1;
    const rawGaussian = mod._slimcv_gaussian_2d_raw;
    if (
      typeof rawGaussian === 'function' &&
      arr.ndim === 2 &&
      sigmas.length === 2 &&
      modes.length === 2 &&
      modes[0] === modes[1] &&
      arr.shape[0] > 0 &&
      arr.shape[1] > 0 &&
      (arr.dtype === 'float64' || arr.dtype === 'float32' || arr.dtype === 'uint8')
    ) {
      const m0 = modes[0] as string;
      const modeCode =
        m0 === 'reflect' || m0 === 'grid-mirror' ? 0 :
        m0 === 'constant' || m0 === 'grid-constant' ? 1 :
        m0 === 'nearest' || m0 === 'edge' ? 2 :
        m0 === 'mirror' ? 3 :
        m0 === 'wrap' || m0 === 'grid-wrap' ? 4 : -1;
      const outDt: DTypeName = out ? out.dtype : (arr.dtype === 'float32' ? 'float32' : 'float64');
      if (modeCode >= 0 && (outDt === 'float32' || outDt === 'float64')) {
        const res = callRawArrayOp(mod, arr, outDt, arr.shape, out, (inPtr, inDt, outPtr, rawOutDt) =>
          rawGaussian.call(
            mod,
            inPtr,
            inDt,
            arr.shape[0],
            arr.shape[1],
            sigmas[0],
            sigmas[1],
            modeCode,
            cval,
            truncate,
            preserve_range ? 1 : 0,
            rawOutDt,
            outPtr,
          ),
        );
        if (res !== null) return res;
      }
    }

    return withInputBuffer(mod, arr, (ptr, dt, sh) =>
      withGaussianVector(
        sigmas,
        gaussianDoubleVectors,
        () => new mod.VectorDouble(),
        0,
        () => toVecDouble(mod, sigmas),
        (sigVec) =>
          withGaussianVector(
            modes,
            gaussianStringVectors,
            () => new mod.VectorString(),
            '',
            () => toVecString(mod, modes),
            (modeVec) => {
              try {
                const wasmArr = mod.filters_gaussian(
                  ptr,
                  dt,
                  sh,
                  sigVec,
                  modeVec,
                  cval,
                  preserve_range,
                  truncate,
                  outDtCode,
                );
                return out ? readOutputIntoOut(wasmArr, out) : readOutputArray(mod, wasmArr);
              } catch (err) {
                throw translateWasmError(mod, err);
              }
            },
          ),
      ),
    );
  }

  function difference_of_gaussians(
    image: ArrayLikeInput,
    low_sigma: number | number[],
    high_sigma: number | number[] | null = null,
    mode: BorderMode | BorderMode[] = 'nearest',
    cval = 0,
    channel_axis: number | null = null,
    truncate = 4.0,
  ): NDArray {
    const arr = asNDArray(image);
    const low = expandWithChannelAxis(low_sigma, arr.ndim, channel_axis, 'low_sigma');
    const high =
      high_sigma === null || high_sigma === undefined
        ? low.map((v, i) =>
            channel_axis !== null && channel_axis !== undefined && i === resolveChannelAxis(channel_axis, arr.ndim)
              ? 0
              : v * 1.6,
          )
        : expandWithChannelAxis(high_sigma, arr.ndim, channel_axis, 'high_sigma');
    const modes = expandAxisValues(mode, arr.ndim, 'mode');

    return withInputBuffer(mod, arr, (ptr, dt, sh) => {
      const lowVec = toVecDouble(mod, low);
      const highVec = toVecDouble(mod, high);
      const modeVec = toVecString(mod, modes);
      try {
        return readOutputArray(
          mod,
          mod.filters_difference_of_gaussians(ptr, dt, sh, lowVec, highVec, modeVec, cval, truncate),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        lowVec.delete();
        highVec.delete();
        modeVec.delete();
      }
    });
  }

  function unsharp_mask(
    image: ArrayLikeInput,
    radius: number | number[] = 1.0,
    amount = 1.0,
    preserve_range = false,
    channel_axis: number | null = null,
  ): NDArray {
    const arr = asNDArray(image);
    const sigmas = expandWithChannelAxis(radius, arr.ndim, channel_axis, 'radius');
    return withInputBuffer(mod, arr, (ptr, dt, sh) => {
      const sigVec = toVecDouble(mod, sigmas);
      try {
        return readOutputArray(mod, mod.filters_unsharp_mask(ptr, dt, sh, sigVec, amount, preserve_range));
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        sigVec.delete();
      }
    });
  }

  // -------------------------------------------------------------------------
  // Edge filters
  // -------------------------------------------------------------------------
  function callEdgeGradient(
    filterName: string,
    image: ArrayLikeInput,
    mask: ArrayLikeInput | null = null,
    axis: number | null = null,
    mode: BorderMode = 'reflect',
    cval = 0.0,
  ): NDArray {
    return withInputBuffer(mod, image, (ptr, dt, sh, arr) => {
      // Only an omitted axis means magnitude. Normalize explicit negative
      // indices before crossing the native -1 sentinel boundary.
      let ax = -1;
      if (axis !== null && axis !== undefined) {
        if (!Number.isInteger(axis) || axis < -arr.ndim || axis >= arr.ndim) {
          throw new RangeError(`axis ${axis} out of bounds for ${arr.ndim}D image`);
        }
        ax = axis < 0 ? arr.ndim + axis : axis;
      }
      return withOptionalInputBuffer(mod, mask, (mPtr, mDt, mSh, mArr) => {
        try {
          return readOutputArray(
            mod,
            mod.filters_edge_gradient(ptr, dt, sh, filterName, ax, mode, cval, mArr !== null, mPtr, mDt, mSh),
          );
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      });
    });
  }

  function sobel(
    image: ArrayLikeInput,
    mask: ArrayLikeInput | null = null,
    axis: number | null = null,
    mode: BorderMode = 'reflect',
    cval = 0.0,
  ): NDArray {
    const rawSobel = mod._slimcv_sobel_2d_raw;
    if (
      typeof rawSobel === 'function' &&
      (mask === null || mask === undefined) &&
      (axis === null || axis === undefined) &&
      mode === 'reflect'
    ) {
      const arr = asNDArray(image);
      if (
        arr.ndim === 2 &&
        arr.shape[0] > 0 &&
        arr.shape[1] > 0 &&
        (arr.dtype === 'float64' || arr.dtype === 'float32' || arr.dtype === 'uint8')
      ) {
        const outDt: DTypeName = arr.dtype === 'float32' ? 'float32' : 'float64';
        const res = callRawArrayOp(mod, arr, outDt, arr.shape, null, (inPtr, inDt, outPtr) =>
          rawSobel.call(mod, inPtr, inDt, arr.shape[0], arr.shape[1], outPtr),
        );
        if (res !== null) return res;
      }
      image = arr;
    }
    return callEdgeGradient('sobel', image, mask, axis, mode, cval);
  }
  function sobel_h(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callEdgeGradient('sobel', image, mask, 0, 'reflect', 0.0);
  }
  function sobel_v(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callEdgeGradient('sobel', image, mask, 1, 'reflect', 0.0);
  }

  function prewitt(
    image: ArrayLikeInput,
    mask: ArrayLikeInput | null = null,
    axis: number | null = null,
    mode: BorderMode = 'reflect',
    cval = 0.0,
  ): NDArray {
    return callEdgeGradient('prewitt', image, mask, axis, mode, cval);
  }
  function prewitt_h(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callEdgeGradient('prewitt', image, mask, 0, 'reflect', 0.0);
  }
  function prewitt_v(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callEdgeGradient('prewitt', image, mask, 1, 'reflect', 0.0);
  }

  function scharr(
    image: ArrayLikeInput,
    mask: ArrayLikeInput | null = null,
    axis: number | null = null,
    mode: BorderMode = 'reflect',
    cval = 0.0,
  ): NDArray {
    return callEdgeGradient('scharr', image, mask, axis, mode, cval);
  }
  function scharr_h(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callEdgeGradient('scharr', image, mask, 0, 'reflect', 0.0);
  }
  function scharr_v(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callEdgeGradient('scharr', image, mask, 1, 'reflect', 0.0);
  }

  function farid(
    image: ArrayLikeInput,
    mask: ArrayLikeInput | null = null,
    axis: number | number[] | null = null,
    mode: BorderMode = 'reflect',
    cval = 0.0,
  ): NDArray {
    const arr = asNDArray(image);
    const axes: number[] =
      axis === null || axis === undefined
        ? Array.from({ length: arr.ndim }, (_, i) => i)
        : Array.isArray(axis)
          ? axis
          : [axis];
    return withInputBuffer(mod, arr, (ptr, dt, sh) =>
      withOptionalInputBuffer(mod, mask, (mPtr, mDt, mSh, mArr) => {
        const axesVec = toVecInt(mod, axes);
        try {
          return readOutputArray(
            mod,
            mod.filters_farid(ptr, dt, sh, axesVec, mode, cval, false, mArr !== null, mPtr, mDt, mSh),
          );
        } catch (err) {
          throw translateWasmError(mod, err);
        } finally {
          axesVec.delete();
        }
      }),
    );
  }

  function callDirectionalFarid(image: ArrayLikeInput, mask: ArrayLikeInput | null, axis: 0 | 1): NDArray {
    return withInputBuffer(mod, image, (ptr, dt, sh) =>
      withOptionalInputBuffer(mod, mask, (mPtr, mDt, mSh, mArr) => {
        const axesVec = toVecInt(mod, [axis]);
        try {
          return readOutputArray(
            mod,
            mod.filters_farid(ptr, dt, sh, axesVec, 'reflect', 0.0, true, mArr !== null, mPtr, mDt, mSh),
          );
        } catch (err) {
          throw translateWasmError(mod, err);
        } finally {
          axesVec.delete();
        }
      }),
    );
  }

  function farid_h(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callDirectionalFarid(image, mask, 0);
  }

  function farid_v(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callDirectionalFarid(image, mask, 1);
  }

  function callSmallEdge(opCode: number, image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return withInputBuffer(mod, image, (ptr, dt, sh) =>
      withOptionalInputBuffer(mod, mask, (mPtr, mDt, mSh, mArr) => {
        try {
          return readOutputArray(
            mod,
            mod.filters_small_edge(ptr, dt, sh, opCode, mArr !== null, mPtr, mDt, mSh),
          );
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function laplace(image: ArrayLikeInput, ksize = 3, mask: ArrayLikeInput | null = null): NDArray {
    if (!Number.isInteger(ksize) || ksize < 3) {
      throw new Error('ksize must be an integer >= 3');
    }
    return callSmallEdge(0, image, mask);
  }

  function roberts(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callSmallEdge(1, image, mask);
  }

  function roberts_pos_diag(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callSmallEdge(2, image, mask);
  }

  function roberts_neg_diag(image: ArrayLikeInput, mask: ArrayLikeInput | null = null): NDArray {
    return callSmallEdge(3, image, mask);
  }

  // -------------------------------------------------------------------------
  // Ridge filters
  // -------------------------------------------------------------------------
  function sato(
    image: ArrayLikeInput,
    sigmas: number | number[] | Iterable<number> = [1, 3, 5, 7, 9],
    black_ridges = true,
    mode: BorderMode = 'reflect',
    cval = 0,
  ): NDArray {
    const s = normalizeSigmasArg(sigmas);
    return withInputBuffer(mod, image, (ptr, dt, sh) => {
      const sigVec = toVecDouble(mod, s);
      try {
        return readOutputArray(mod, mod.filters_sato(ptr, dt, sh, sigVec, black_ridges, mode, cval));
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        sigVec.delete();
      }
    });
  }

  function meijering(
    image: ArrayLikeInput,
    sigmas: number | number[] | Iterable<number> = [1, 3, 5, 7, 9],
    alpha: number | null = null,
    black_ridges = true,
    mode: BorderMode = 'reflect',
    cval = 0,
  ): NDArray {
    const s = normalizeSigmasArg(sigmas);
    return withInputBuffer(mod, image, (ptr, dt, sh) => {
      const sigVec = toVecDouble(mod, s);
      try {
        return readOutputArray(
          mod,
          mod.filters_meijering(ptr, dt, sh, sigVec, alpha !== null && alpha !== undefined, alpha ?? 0, black_ridges, mode, cval),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        sigVec.delete();
      }
    });
  }

  function callFrangi(
    image: ArrayLikeInput,
    sigmas: number[],
    alpha: number,
    beta: number,
    gamma: number | null,
    blackRidges: boolean,
    mode: BorderMode,
    cval: number,
    finishHessian: boolean,
  ): NDArray {
    return withInputBuffer(mod, image, (ptr, dt, sh) => {
      const sigVec = toVecDouble(mod, sigmas);
      try {
        return readOutputArray(
          mod,
          mod.filters_frangi(
            ptr,
            dt,
            sh,
            sigVec,
            alpha,
            beta,
            gamma !== null && gamma !== undefined,
            gamma ?? 0,
            blackRidges,
            mode,
            cval,
            finishHessian,
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        sigVec.delete();
      }
    });
  }

  function frangi(
    image: ArrayLikeInput,
    sigmas: number | number[] | Iterable<number> = [1, 3, 5, 7, 9],
    scale_range: [number, number] | null = null,
    scale_step: number | null = null,
    alpha = 0.5,
    beta = 0.5,
    gamma: number | null = null,
    black_ridges = true,
    mode: BorderMode = 'reflect',
    cval = 0,
  ): NDArray {
    const s = resolveSigmasFromRange(sigmas, scale_range, scale_step);
    return callFrangi(image, s, alpha, beta, gamma, black_ridges, mode, cval, false);
  }

  function hessian(
    image: ArrayLikeInput,
    sigmas: number | number[] | Iterable<number> = [1, 3, 5, 7, 9],
    scale_range: [number, number] | null = null,
    scale_step: number | null = null,
    alpha = 0.5,
    beta = 0.5,
    gamma: number | null = 15,
    black_ridges = true,
    mode: BorderMode = 'reflect',
    cval = 0,
  ): NDArray {
    const s = resolveSigmasFromRange(sigmas, scale_range, scale_step);
    return callFrangi(image, s, alpha, beta, gamma, black_ridges, mode, cval, true);
  }

  // -------------------------------------------------------------------------
  // Gabor
  // -------------------------------------------------------------------------
  function gabor_kernel(
    frequency: number,
    theta = 0,
    bandwidth = 1,
    sigma_x: number | null = null,
    sigma_y: number | null = null,
    n_stds = 3,
    offset = 0,
    dtype: DTypeName = 'complex128',
  ): NDArray {
    if (dtype !== 'complex64' && dtype !== 'complex128') {
      throw new Error('dtype must be complex64 or complex128');
    }
    try {
      return readOutputArray(
        mod,
        mod.filters_gabor_kernel(
          frequency,
          theta,
          bandwidth,
          sigma_x !== null && sigma_x !== undefined,
          sigma_x ?? 0,
          sigma_y !== null && sigma_y !== undefined,
          sigma_y ?? 0,
          n_stds,
          offset,
          dtype === 'complex64',
          false,
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function gabor(
    image: ArrayLikeInput,
    frequency: number,
    theta = 0,
    bandwidth = 1,
    sigma_x: number | null = null,
    sigma_y: number | null = null,
    n_stds = 3,
    offset = 0,
    mode: BorderMode = 'reflect',
    cval = 0,
  ): [NDArray, NDArray] {
    return withInputBuffer(mod, image, (ptr, dt, sh) => {
      try {
        const res = readOutputArrayList(
          mod,
          mod.filters_gabor(
            ptr,
            dt,
            sh,
            frequency,
            theta,
            bandwidth,
            sigma_x !== null && sigma_x !== undefined,
            sigma_x ?? 0,
            sigma_y !== null && sigma_y !== undefined,
            sigma_y ?? 0,
            n_stds,
            offset,
            mode,
            cval,
          ),
        );
        return [res[0], res[1]];
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    });
  }

  // -------------------------------------------------------------------------
  // Median, correlate_sparse, rank_order, hysteresis
  // -------------------------------------------------------------------------
  function median(
    image: ArrayLikeInput,
    footprint: ArrayLikeInput | null = null,
    out: NDArray | DTypeName | null = null,
    mode: BorderMode = 'nearest',
    cval = 0.0,
    behavior: 'ndimage' | 'rank' = 'ndimage',
  ): NDArray {
    if (behavior === 'rank') {
      return rank.median(image, footprint, out instanceof NDArray ? out : null);
    }
    const arr = asNDArray(image);
    const fp = footprint === null || footprint === undefined ? defaultRankFootprint(arr.ndim) : asNDArray(footprint);
    const outArr = out instanceof NDArray ? out : null;
    const outDtCode = outArr ? dtypeToCode(outArr.dtype) : typeof out === 'string' ? dtypeToCode(out) : -1;
    const rawMedian = mod._slimcv_median_3x3_raw;
    if (
      typeof rawMedian === 'function' &&
      arr.ndim === 2 &&
      arr.shape[0] >= 3 &&
      arr.shape[1] >= 3 &&
      fp.ndim === 2 &&
      fp.shape[0] === 3 &&
      fp.shape[1] === 3 &&
      (arr.dtype === 'uint8' || arr.dtype === 'float32' || arr.dtype === 'float64') &&
      (outDtCode === -1 || outDtCode === dtypeToCode(arr.dtype))
    ) {
      const modeCode =
        mode === 'reflect' || (mode as string) === 'grid-mirror' ? 0 :
        mode === 'constant' || (mode as string) === 'grid-constant' ? 1 :
        mode === 'nearest' || mode === 'edge' ? 2 :
        mode === 'mirror' ? 3 :
        mode === 'wrap' || (mode as string) === 'grid-wrap' ? 4 : -1;
      if (modeCode >= 0) {
        let mask = 0;
        const fpData = fp.data as any;
        for (let i = 0; i < 9; ++i) {
          if (Number(fpData[i]) !== 0) mask |= 1 << i;
        }
        if (mask === 0b111111111 || mask === 0b010111010) {
          const isCross = mask === 0b010111010 ? 1 : 0;
          const res = callRawArrayOp(mod, arr, arr.dtype, arr.shape, outArr, (inPtr, inDt, outPtr) =>
            rawMedian.call(mod, inPtr, inDt, arr.shape[0], arr.shape[1], isCross, modeCode, cval, outPtr),
          );
          if (res !== null) return res;
        }
      }
    }

    return withInputBuffer(mod, arr, (ptr, dt, sh) =>
      withInputBuffer(mod, fp, (fpPtr, fpDt, fpSh) => {
        try {
          const wasmArr = mod.filters_median(ptr, dt, sh, fpPtr, fpDt, fpSh, mode, cval, outDtCode);
          return outArr ? readOutputIntoOut(wasmArr, outArr) : readOutputArray(mod, wasmArr);
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function correlate_sparse(
    image: ArrayLikeInput,
    kernel: ArrayLikeInput,
    mode: BorderMode | 'symmetric' | 'valid' = 'reflect',
  ): NDArray {
    return withInputBuffer(mod, image, (ptr, dt, sh) =>
      withInputBuffer(mod, kernel, (kPtr, kDt, kSh) => {
        try {
          return readOutputArray(mod, mod.filters_correlate_sparse(ptr, dt, sh, kPtr, kDt, kSh, mode));
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function convolve(
    image: ArrayLikeInput,
    weights: ArrayLikeInput,
    mode: BorderMode = 'reflect',
    cval = 0.0,
  ): NDArray {
    return withInputBuffer(mod, image, (ptr, dt, sh) =>
      withInputBuffer(mod, weights, (kPtr, kDt, kSh) => {
        try {
          return readOutputArray(mod, mod.filters_convolve_nd(ptr, dt, sh, kPtr, kDt, kSh, mode, cval, true));
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function correlate(
    image: ArrayLikeInput,
    weights: ArrayLikeInput,
    mode: BorderMode = 'reflect',
    cval = 0.0,
  ): NDArray {
    return withInputBuffer(mod, image, (ptr, dt, sh) =>
      withInputBuffer(mod, weights, (kPtr, kDt, kSh) => {
        try {
          return readOutputArray(mod, mod.filters_convolve_nd(ptr, dt, sh, kPtr, kDt, kSh, mode, cval, false));
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function fftconvolve(
    in1: ArrayLikeInput,
    in2: ArrayLikeInput,
    mode: 'full' | 'same' | 'valid' = 'full',
  ): NDArray {
    return withInputBuffer(mod, in1, (p1, dt1, sh1) =>
      withInputBuffer(mod, in2, (p2, dt2, sh2) => {
        try {
          return readOutputArray(mod, mod.filters_fftconvolve_nd(p1, dt1, sh1, p2, dt2, sh2, mode, false));
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function oaconvolve(
    in1: ArrayLikeInput,
    in2: ArrayLikeInput,
    mode: 'full' | 'same' | 'valid' = 'full',
  ): NDArray {
    return withInputBuffer(mod, in1, (p1, dt1, sh1) =>
      withInputBuffer(mod, in2, (p2, dt2, sh2) => {
        try {
          return readOutputArray(mod, mod.filters_fftconvolve_nd(p1, dt1, sh1, p2, dt2, sh2, mode, true));
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function rank_order(image: ArrayLikeInput): [NDArray, NDArray] {
    return withInputBuffer(mod, image, (ptr, dt, sh) => {
      try {
        const res = readOutputArrayList(mod, mod.filters_rank_order(ptr, dt, sh));
        return [res[0], res[1]];
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    });
  }

  function apply_hysteresis_threshold(
    image: ArrayLikeInput,
    low: number | ArrayLikeInput,
    high: number | ArrayLikeInput,
  ): NDArray {
    const lowIn = typeof low === 'number' ? new NDArray(new Float64Array([low]), [], 'float64') : low;
    const highIn = typeof high === 'number' ? new NDArray(new Float64Array([high]), [], 'float64') : high;
    return withInputBuffer(mod, image, (ptr, dt, sh) =>
      withInputBuffer(mod, lowIn, (lPtr, lDt, lSh) =>
        withInputBuffer(mod, highIn, (hPtr, hDt, hSh) => {
          try {
            return readOutputArray(
              mod,
              mod.filters_apply_hysteresis_threshold(ptr, dt, sh, lPtr, lDt, lSh, hPtr, hDt, hSh),
            );
          } catch (err) {
            throw translateWasmError(mod, err);
          }
        }),
      ),
    );
  }

  // -------------------------------------------------------------------------
  // Thresholding functions
  // -------------------------------------------------------------------------
  type HistInput = ArrayLikeInput | [ArrayLikeInput, ArrayLikeInput] | null | undefined;

  function withHistBuffers<T>(
    hist: HistInput,
    fn: (
      hasHist: boolean,
      cPtr: number,
      cDt: number,
      cSh: any,
      cenPtr: number,
      cenDt: number,
      cenSh: any,
    ) => T,
  ): T {
    if (hist === null || hist === undefined) {
      const empty = new mod.VectorDouble();
      try {
        return fn(false, 0, -1, empty, 0, -1, empty);
      } finally {
        empty.delete();
      }
    }
    if (
      Array.isArray(hist) &&
      hist.length === 2 &&
      (Array.isArray(hist[0]) || ArrayBuffer.isView(hist[0]) || hist[0] instanceof NDArray)
    ) {
      return withInputBuffer(mod, hist[0] as ArrayLikeInput, (cPtr, cDt, cSh) =>
        withInputBuffer(mod, hist[1] as ArrayLikeInput, (cenPtr, cenDt, cenSh) =>
          fn(true, cPtr, cDt, cSh, cenPtr, cenDt, cenSh),
        ),
      );
    }
    return withInputBuffer(mod, hist as ArrayLikeInput, (cPtr, cDt, cSh) => {
      const empty = new mod.VectorDouble();
      try {
        return fn(true, cPtr, cDt, cSh, 0, -1, empty);
      } finally {
        empty.delete();
      }
    });
  }

  function threshold_otsu(image: ArrayLikeInput | null = null, nbins = 256, hist: HistInput = null): number {
    return withOptionalInputBuffer(mod, image, (ptr, dt, sh, arr) =>
      withHistBuffers(hist, (hasHist, cPtr, cDt, cSh, cenPtr, cenDt, cenSh) => {
        try {
          return mod.filters_threshold_otsu(
            arr !== null,
            ptr,
            dt,
            sh,
            nbins,
            hasHist,
            cPtr,
            cDt,
            cSh,
            cenPtr,
            cenDt,
            cenSh,
          );
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function threshold_mean(image: ArrayLikeInput): number {
    return withInputBuffer(mod, image, (ptr, dt, sh) => {
      try {
        return mod.filters_threshold_mean(ptr, dt, sh);
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    });
  }

  function threshold_li(
    image: ArrayLikeInput,
    tolerance: number | null = null,
    initial_guess: number | null = null,
    iter_callback: ((val: number) => void) | null = null,
  ): number {
    if (isOptionsObject(tolerance)) {
      const opts = tolerance as Record<string, any>;
      return threshold_li(image, opts.tolerance ?? null, opts.initial_guess ?? null, opts.iter_callback ?? null);
    }
    return withInputBuffer(mod, image, (ptr, dt, sh) => {
      try {
        return mod.filters_threshold_li(
          ptr,
          dt,
          sh,
          tolerance !== null && tolerance !== undefined,
          tolerance ?? 0,
          initial_guess !== null && initial_guess !== undefined,
          initial_guess ?? 0,
          iter_callback ?? null,
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    });
  }

  function threshold_isodata(
    image: ArrayLikeInput | null = null,
    nbins = 256,
    return_all = false,
    hist: HistInput = null,
  ): number | NDArray {
    const out = withOptionalInputBuffer(mod, image, (ptr, dt, sh, arr) =>
      withHistBuffers(hist, (hasHist, cPtr, cDt, cSh, cenPtr, cenDt, cenSh) => {
        try {
          return readOutputArray(
            mod,
            mod.filters_threshold_histogram(
              'isodata',
              arr !== null,
              ptr,
              dt,
              sh,
              nbins,
              hasHist,
              cPtr,
              cDt,
              cSh,
              cenPtr,
              cenDt,
              cenSh,
              return_all,
            ),
          );
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
    return return_all ? out : Number((out.data as Float64Array)[0]);
  }

  function threshold_yen(image: ArrayLikeInput | null = null, nbins = 256, hist: HistInput = null): number {
    const out = withOptionalInputBuffer(mod, image, (ptr, dt, sh, arr) =>
      withHistBuffers(hist, (hasHist, cPtr, cDt, cSh, cenPtr, cenDt, cenSh) => {
        try {
          return readOutputArray(
            mod,
            mod.filters_threshold_histogram(
              'yen',
              arr !== null,
              ptr,
              dt,
              sh,
              nbins,
              hasHist,
              cPtr,
              cDt,
              cSh,
              cenPtr,
              cenDt,
              cenSh,
              false,
            ),
          );
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
    return Number((out.data as Float64Array)[0]);
  }

  function threshold_triangle(image: ArrayLikeInput, nbins = 256): number {
    const out = withInputBuffer(mod, image, (ptr, dt, sh) => {
      const empty = new mod.VectorDouble();
      try {
        return readOutputArray(
          mod,
          mod.filters_threshold_histogram('triangle', true, ptr, dt, sh, nbins, false, 0, -1, empty, 0, -1, empty, false),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        empty.delete();
      }
    });
    return Number((out.data as Float64Array)[0]);
  }

  function threshold_minimum(
    image: ArrayLikeInput | null = null,
    nbins = 256,
    max_num_iter = 10000,
    hist: HistInput = null,
  ): number {
    return withOptionalInputBuffer(mod, image, (ptr, dt, sh, arr) =>
      withHistBuffers(hist, (hasHist, cPtr, cDt, cSh, cenPtr, cenDt, cenSh) => {
        try {
          return mod.filters_threshold_minimum(
            arr !== null,
            ptr,
            dt,
            sh,
            nbins,
            max_num_iter,
            hasHist,
            cPtr,
            cDt,
            cSh,
            cenPtr,
            cenDt,
            cenSh,
          );
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function threshold_multiotsu(
    image: ArrayLikeInput | null = null,
    classes = 3,
    nbins = 256,
    hist: HistInput = null,
  ): NDArray {
    return withOptionalInputBuffer(mod, image, (ptr, dt, sh, arr) =>
      withHistBuffers(hist, (hasHist, cPtr, cDt, cSh, cenPtr, cenDt, cenSh) => {
        try {
          return readOutputArray(
            mod,
            mod.filters_threshold_multiotsu(
              arr !== null,
              ptr,
              dt,
              sh,
              classes,
              nbins,
              hasHist,
              cPtr,
              cDt,
              cSh,
              cenPtr,
              cenDt,
              cenSh,
            ),
          );
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      }),
    );
  }

  function threshold_niblack(image: ArrayLikeInput, window_size: number | number[] = 15, k = 0.2): NDArray {
    const arr = asNDArray(image);
    const win = expandAxisValues(window_size, arr.ndim, 'window_size');
    return withInputBuffer(mod, arr, (ptr, dt, sh) => {
      const winVec = toVecDouble(mod, win);
      try {
        return readOutputArray(mod, mod.filters_local_threshold(ptr, dt, sh, winVec, 'niblack', k, false, 0));
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        winVec.delete();
      }
    });
  }

  function threshold_sauvola(
    image: ArrayLikeInput,
    window_size: number | number[] = 15,
    k = 0.2,
    r: number | null = null,
  ): NDArray {
    const arr = asNDArray(image);
    const win = expandAxisValues(window_size, arr.ndim, 'window_size');
    return withInputBuffer(mod, arr, (ptr, dt, sh) => {
      const winVec = toVecDouble(mod, win);
      try {
        return readOutputArray(
          mod,
          mod.filters_local_threshold(
            ptr,
            dt,
            sh,
            winVec,
            'sauvola',
            k,
            r !== null && r !== undefined,
            r ?? 0,
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        winVec.delete();
      }
    });
  }

  function threshold_local(
    image: ArrayLikeInput,
    block_size: number | number[] = 3,
    method: 'gaussian' | 'mean' | 'median' | 'generic' = 'gaussian',
    offset = 0,
    mode: BorderMode = 'reflect',
    param: number | number[] | ((vals: Float64Array) => number) | null = null,
    cval = 0,
  ): NDArray {
    const arr = asNDArray(image);
    const block = expandAxisValues(block_size, arr.ndim, 'block_size');
    if (method === 'generic') {
      if (typeof param !== 'function') {
        throw new Error('Must include a function to use with the `generic` method.');
      }
      if (block.some((b) => b <= 0 || b % 2 === 0)) {
        throw new Error(`block_size must be odd! Given [${block.join(', ')}]`);
      }
      const ndim = arr.ndim;
      const out = NDArray.zeros(arr.shape, 'float64');
      const outData = out.data as Float64Array;
      const srcData = arr.data as any;
      const winSize = block.reduce((a, b) => a * b, 1);
      const buf = new Float64Array(winSize);
      const coord = new Array<number>(ndim).fill(0);
      const half = block.map((b) => Math.floor(b / 2));
      const wCoord = new Array<number>(ndim).fill(0);

      const mapCoord = (x: number, len: number): number => {
        if (x >= 0 && x < len) return x;
        if (mode === 'constant') return -1;
        if (mode === 'nearest' || mode === 'edge') return Math.max(0, Math.min(len - 1, x));
        if (mode === 'wrap') {
          const r = x % len;
          return r < 0 ? r + len : r;
        }
        if (len === 1) return 0;
        const period = mode === 'reflect' ? 2 * len : 2 * (len - 1);
        let r = x % period;
        if (r < 0) r += period;
        return r < len ? r : mode === 'reflect' ? period - 1 - r : period - r;
      };

      for (let i = 0; i < arr.size; ++i) {
        wCoord.fill(0);
        for (let k = 0; k < winSize; ++k) {
          let sIdx = 0;
          let inBounds = true;
          for (let d = 0; d < ndim; ++d) {
            const m = mapCoord(coord[d] + wCoord[d] - half[d], arr.shape[d]);
            if (m < 0) {
              inBounds = false;
              break;
            }
            sIdx += m * arr.strides[d];
          }
          buf[k] = inBounds ? Number(srcData[sIdx]) : cval;
          for (let d = ndim - 1; d >= 0; --d) {
            if (++wCoord[d] < block[d]) break;
            wCoord[d] = 0;
          }
        }
        outData[i] = param(buf) - offset;
        for (let d = ndim - 1; d >= 0; --d) {
          if (++coord[d] < arr.shape[d]) break;
          coord[d] = 0;
        }
      }
      return out;
    }

    const sigmas: number[] =
      param === null || param === undefined || typeof param === 'function'
        ? []
        : Array.isArray(param)
          ? param
          : [param];

    return withInputBuffer(mod, arr, (ptr, dt, sh) => {
      const blockVec = toVecDouble(mod, block);
      const sigVec = toVecDouble(mod, sigmas);
      try {
        return readOutputArray(
          mod,
          mod.filters_threshold_local(ptr, dt, sh, blockVec, method, offset, mode, sigVec, cval),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        blockVec.delete();
        sigVec.delete();
      }
    });
  }

  // -------------------------------------------------------------------------
  // filters.rank / filters.rank.bilateral / filters.rank.generic (53 APIs)
  // -------------------------------------------------------------------------
  function runRank(
    opCode: number,
    image: ArrayLikeInput,
    footprint: ArrayLikeInput | null,
    out: RankArgument = null,
    mask: ArrayLikeInput | null = null,
    shift_x = 0,
    shift_y = 0,
    shift_z = 0,
    p0 = 0.0,
    p1 = 1.0,
    s0 = 10,
    s1 = 10,
    n_bins: number | null = null,
  ): NDArray {
    if (isOptionsObject(out)) {
      const opts = out as Record<string, any>;
      out = opts.out ?? null;
      mask = opts.mask ?? null;
      shift_x = opts.shift_x ?? 0;
      shift_y = opts.shift_y ?? 0;
      if (opCode === 16) {
        n_bins = opts.n_bins ?? null;
      } else if (opCode >= 17 && opCode <= 25) {
        p0 = opts.p0 ?? 0;
        if (opCode !== 23 && opCode !== 25) p1 = opts.p1 ?? 1;
      } else if (opCode >= 26 && opCode <= 28) {
        s0 = opts.s0 ?? 10;
        s1 = opts.s1 ?? 10;
      } else {
        shift_z = opts.shift_z ?? 0;
      }
    }

    const arr = asNDArray(image);
    const ndim = arr.ndim;
    if (ndim < 1 || ndim > 4) throw new RangeError('Rank image must have 1 to 4 dimensions');
    const fp = footprint == null ? defaultRankFootprint(ndim) : asNDArray(footprint);
    const outArr = out instanceof NDArray ? out : null;
    const outDtCode = outArr ? dtypeToCode(outArr.dtype) : typeof out === 'string' ? dtypeToCode(out) : -1;
    const useND = ndim === 1 || ndim === 4 || (ndim === 3 && opCode >= 16 && opCode <= 28);
    if (useND) {
      checkRankLayout(arr);
      checkRankLayout(fp);
      if (outDtCode === undefined || (out != null && !outArr && typeof out !== 'string')) {
        throw new TypeError('Rank output must be an NDArray or dtype');
      }
      if (outArr) {
        checkRankLayout(outArr);
        if (outArr.ndim !== ndim + Number(opCode === 16) || arr.shape.some((d, i) => d !== outArr.shape[i])) {
          throw new RangeError('Rank output shape must match image shape and histogram depth');
        }
        if (opCode === 16) {
          const depth = outArr.shape[ndim];
          if (n_bins != null && n_bins !== depth) throw new RangeError('Rank output depth must match n_bins');
          n_bins = depth;
        }
        // Check the original views: asNDArray and the WASM staging buffers may have copied them.
        if (rankOverlaps(outArr, image) || rankOverlaps(outArr, footprint) || rankOverlaps(outArr, mask)) {
          throw new RangeError('Rank output must not overlap the image, footprint or mask');
        }
      }
      if (shift_x !== (shift_x | 0) || (ndim > 1 && shift_y !== (shift_y | 0)) ||
          (ndim === 4 && shift_z !== (shift_z | 0)) || s0 !== (s0 | 0) || s1 !== (s1 | 0)) {
        throw new RangeError('Rank shifts and bilateral radii must be signed 32-bit integers');
      }
      if (n_bins != null && (n_bins <= 0 || n_bins !== (n_bins | 0))) {
        throw new RangeError('n_bins must be a positive integer');
      }
    }
    const nBinsArg = n_bins ?? -1;

    return withInputBuffer(mod, arr, (ptr, dt, sh) =>
      withInputBuffer(mod, fp, (fpPtr, fpDt, fpSh) =>
        withOptionalInputBuffer(mod, mask, (mPtr, mDt, mSh, mArr) => {
          if (useND && mArr) checkRankLayout(mArr);
          try {
            const wasmArr = mod.rank_apply(
              ptr,
              dt,
              sh,
              fpPtr,
              fpDt,
              fpSh,
              mArr !== null,
              mPtr,
              mDt,
              mSh,
              opCode,
              outDtCode,
              shift_x | 0,
              shift_y | 0,
              shift_z | 0,
              p0,
              p1,
              s0 | 0,
              s1 | 0,
              nBinsArg | 0,
            );
            return outArr ? readOutputIntoOut(wasmArr, outArr) : readOutputArray(mod, wasmArr);
          } catch (err) {
            throw translateWasmError(mod, err);
          }
        }),
      ),
    );
  }

  function makeStandardRank(opCode: number) {
    return (
      image: ArrayLikeInput,
      footprint: ArrayLikeInput,
      out: RankArgument<{ shift_z?: number }> = null,
      mask: ArrayLikeInput | null = null,
      shift_x = 0,
      shift_y = 0,
      shift_z = 0,
    ): NDArray => runRank(opCode, image, footprint, out, mask, shift_x, shift_y, shift_z);
  }

  function makePercentile2Rank(opCode: number) {
    return (
      image: ArrayLikeInput,
      footprint: ArrayLikeInput,
      out: RankArgument<{ p0?: number; p1?: number }> = null,
      mask: ArrayLikeInput | null = null,
      shift_x = 0,
      shift_y = 0,
      p0 = 0,
      p1 = 1,
    ): NDArray => runRank(opCode, image, footprint, out, mask, shift_x, shift_y, 0, p0, p1);
  }

  function makePercentile1Rank(opCode: number) {
    return (
      image: ArrayLikeInput,
      footprint: ArrayLikeInput,
      out: RankArgument<{ p0?: number }> = null,
      mask: ArrayLikeInput | null = null,
      shift_x = 0,
      shift_y = 0,
      p0 = 0,
    ): NDArray => runRank(opCode, image, footprint, out, mask, shift_x, shift_y, 0, p0, 0);
  }

  function makeBilateralRank(opCode: number) {
    return (
      image: ArrayLikeInput,
      footprint: ArrayLikeInput,
      out: RankArgument<{ s0?: number; s1?: number }> = null,
      mask: ArrayLikeInput | null = null,
      shift_x = 0,
      shift_y = 0,
      s0 = 10,
      s1 = 10,
    ): NDArray => runRank(opCode, image, footprint, out, mask, shift_x, shift_y, 0, 0, 1, s0, s1);
  }

  const rank_minimum = makeStandardRank(0);
  const rank_maximum = makeStandardRank(1);
  const rank_mean = makeStandardRank(2);
  const rank_sum = makeStandardRank(3);
  const rank_pop = makeStandardRank(4);
  const rank_gradient = makeStandardRank(5);
  const rank_median = (
    image: ArrayLikeInput,
    footprint: ArrayLikeInput | null = null,
    out: RankArgument<{ shift_z?: number }> = null,
    mask: ArrayLikeInput | null = null,
    shift_x = 0,
    shift_y = 0,
    shift_z = 0,
  ): NDArray => runRank(6, image, footprint, out, mask, shift_x, shift_y, shift_z);
  const rank_modal = makeStandardRank(7);
  const rank_entropy = makeStandardRank(8);
  const rank_autolevel = makeStandardRank(9);
  const rank_equalize = makeStandardRank(10);
  const rank_enhance_contrast = makeStandardRank(11);
  const rank_threshold = makeStandardRank(12);
  const rank_geometric_mean = makeStandardRank(13);
  const rank_noise_filter = makeStandardRank(14);
  const rank_subtract_mean = makeStandardRank(15);
  const rank_windowed_histogram = (
    image: ArrayLikeInput,
    footprint: ArrayLikeInput,
    out: RankArgument<{ n_bins?: number | null }> = null,
    mask: ArrayLikeInput | null = null,
    shift_x = 0,
    shift_y = 0,
    n_bins: number | null = null,
  ): NDArray => runRank(16, image, footprint, out, mask, shift_x, shift_y, 0, 0, 1, 10, 10, n_bins);

  const rank_autolevel_percentile = makePercentile2Rank(17);
  const rank_enhance_contrast_percentile = makePercentile2Rank(18);
  const rank_gradient_percentile = makePercentile2Rank(19);
  const rank_mean_percentile = makePercentile2Rank(20);
  const rank_pop_percentile = makePercentile2Rank(21);
  const rank_subtract_mean_percentile = makePercentile2Rank(22);
  const rank_threshold_percentile = makePercentile1Rank(23);
  const rank_sum_percentile = makePercentile2Rank(24);
  const rank_percentile = makePercentile1Rank(25);

  const rank_mean_bilateral = makeBilateralRank(26);
  const rank_pop_bilateral = makeBilateralRank(27);
  const rank_sum_bilateral = makeBilateralRank(28);

  const rank_otsu = makeStandardRank(29);
  const rank_majority = makeStandardRank(30);

  const rankBilateral = {
    mean_bilateral: rank_mean_bilateral,
    pop_bilateral: rank_pop_bilateral,
    sum_bilateral: rank_sum_bilateral,
  };

  const rankGeneric = {
    autolevel: rank_autolevel,
    enhance_contrast: rank_enhance_contrast,
    entropy: rank_entropy,
    equalize: rank_equalize,
    geometric_mean: rank_geometric_mean,
    gradient: rank_gradient,
    majority: rank_majority,
    maximum: rank_maximum,
    mean: rank_mean,
    median: rank_median,
    minimum: rank_minimum,
    modal: rank_modal,
    noise_filter: rank_noise_filter,
    otsu: rank_otsu,
    pop: rank_pop,
    subtract_mean: rank_subtract_mean,
    sum: rank_sum,
    threshold: rank_threshold,
    windowed_histogram: rank_windowed_histogram,
  };

  const rank = {
    autolevel: rank_autolevel,
    autolevel_percentile: rank_autolevel_percentile,
    enhance_contrast: rank_enhance_contrast,
    enhance_contrast_percentile: rank_enhance_contrast_percentile,
    entropy: rank_entropy,
    equalize: rank_equalize,
    geometric_mean: rank_geometric_mean,
    gradient: rank_gradient,
    gradient_percentile: rank_gradient_percentile,
    majority: rank_majority,
    maximum: rank_maximum,
    mean: rank_mean,
    mean_bilateral: rank_mean_bilateral,
    mean_percentile: rank_mean_percentile,
    median: rank_median,
    minimum: rank_minimum,
    modal: rank_modal,
    noise_filter: rank_noise_filter,
    otsu: rank_otsu,
    percentile: rank_percentile,
    pop: rank_pop,
    pop_bilateral: rank_pop_bilateral,
    pop_percentile: rank_pop_percentile,
    subtract_mean: rank_subtract_mean,
    subtract_mean_percentile: rank_subtract_mean_percentile,
    sum: rank_sum,
    sum_bilateral: rank_sum_bilateral,
    sum_percentile: rank_sum_percentile,
    threshold: rank_threshold,
    threshold_percentile: rank_threshold_percentile,
    windowed_histogram: rank_windowed_histogram,
    bilateral: rankBilateral,
    generic: rankGeneric,
  };

  function uniform_filter(
    image: ArrayLikeInput,
    size: number | number[] = 3,
    mode: BorderMode = 'reflect',
    cval = 0,
  ): NDArray {
    const arr = asNDArray(image);
    const sizes = Array.isArray(size) ? size : [size];
    const vecSize = toVecDouble(mod, sizes);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) => {
        const out = mod.exposed_uniform_filter(ptr, dt, sh, vecSize, mode, cval);
        try {
          return readOutputArray(mod, out);
        } finally {
          out.delete?.();
        }
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vecSize.delete();
    }
  }

  function gaussian_iir(
    image: ArrayLikeInput,
    sigma: number | number[] = 1.0,
    order = 0,
    method: 'young_van_vliet' | 'yvv' | 'deriche' = 'young_van_vliet',
    options: {
      channel_axis?: number | null;
      out?: NDArray | null;
    } = {},
  ): NDArray {
    const arr = asNDArray(image);
    const sigmas = expandWithChannelAxis(sigma, arr.ndim, options.channel_axis ?? null, 'sigma');
    const vecSigmas = toVecDouble(mod, sigmas);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.filters_gaussian_iir(ptr, dt, sh, vecSigmas, order, method),
          options.out ?? undefined,
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vecSigmas.delete();
    }
  }

  function guided_filter(
    guide: ArrayLikeInput,
    src: ArrayLikeInput,
    radius = 4,
    eps = 0.01,
    options: { subsample?: number } = {},
  ): NDArray {
    const subsample = options.subsample ?? 1;
    try {
      return withInputBuffer(mod, asNDArray(guide), (gPtr, gDt, gSh) =>
        withInputBuffer(mod, asNDArray(src), (sPtr, sDt, sSh) =>
          readOutputArray(
            mod,
            mod.filters_guided_filter(gPtr, gDt, gSh, sPtr, sDt, sSh, radius, eps, subsample),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function bilateral_grid(
    image: ArrayLikeInput,
    sigma_spatial = 4.0,
    sigma_range = 0.1,
  ): NDArray {
    try {
      return withInputBuffer(mod, asNDArray(image), (ptr, dt, sh) =>
        readOutputArray(mod, mod.filters_bilateral_grid(ptr, dt, sh, sigma_spatial, sigma_range)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function permutohedral_filter(
    features: ArrayLikeInput,
    values: ArrayLikeInput,
    spatial_std = 1.0,
  ): NDArray {
    try {
      return withInputBuffer(mod, asNDArray(features), (fPtr, fDt, fSh) =>
        withInputBuffer(mod, asNDArray(values), (vPtr, vDt, vSh) =>
          readOutputArray(
            mod,
            mod.filters_permutohedral_filter(fPtr, fDt, fSh, vPtr, vDt, vSh, spatial_std),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function anisotropic_diffusion(
    image: ArrayLikeInput,
    options: AnisotropicDiffusionOptions = {},
  ): NDArray {
    const {
      method = 'pm_g2',
      kappa = 0.1,
      num_iter = 20,
      tau = 0.25,
      sigma = 1.0,
      rho = 4.0,
      scheme = 'aos',
    } = options;
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.filters_anisotropic_diffusion(
            ptr, dt, sh,
            method, Number(kappa), Math.trunc(num_iter), Number(tau), Number(sigma), Number(rho), scheme,
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function domain_transform(
    image: ArrayLikeInput,
    options: DomainTransformOptions = {},
  ): NDArray {
    const {
      sigma_s = 10.0,
      sigma_r = 0.2,
      num_iter = 3,
      mode = 'rf',
      guide = null,
    } = options;
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        withOptionalInputBuffer(mod, guide, (gPtr, gDt, gSh) =>
          readOutputArray(
            mod,
            mod.filters_domain_transform(
              ptr, dt, sh,
              Number(sigma_s), Number(sigma_r), Math.trunc(num_iter), mode,
              gPtr, gDt, gSh,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function steerable_pyramid(
    image: ArrayLikeInput,
    options: SteerablePyramidOptions = {},
  ): SteerablePyramidResult {
    const {
      num_scales = 3,
      num_orientations = 4,
      return_reconstructed = false,
    } = options;
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) => {
        const box = mod.filters_steerable_pyramid(
          ptr, dt, sh,
          Math.trunc(num_scales), Math.trunc(num_orientations), Boolean(return_reconstructed),
        );
        let highpass: NDArray;
        let flatBands: NDArray[];
        let lowpass: NDArray;
        try {
          highpass = readOutputArray(mod, box.highpass);
        } catch (err) {
          try { box.bands?.delete?.(); } catch {}
          try { box.lowpass?.delete?.(); } catch {}
          try { box.reconstructed?.delete?.(); } catch {}
          throw err;
        }
        try {
          flatBands = readOutputArrayList(mod, box.bands);
        } catch (err) {
          try { box.lowpass?.delete?.(); } catch {}
          try { box.reconstructed?.delete?.(); } catch {}
          throw err;
        }
        try {
          lowpass = readOutputArray(mod, box.lowpass);
        } catch (err) {
          try { box.reconstructed?.delete?.(); } catch {}
          throw err;
        }
        let reconstructed: NDArray | undefined;
        if (box.hasReconstructed) {
          reconstructed = readOutputArray(mod, box.reconstructed);
        } else {
          try { box.reconstructed?.delete?.(); } catch {}
        }
        const nScales = box.numScales;
        const nOrients = box.numOrientations;
        const bands: NDArray[][] = [];
        for (let s = 0; s < nScales; ++s) {
          bands.push(flatBands.slice(s * nOrients, (s + 1) * nOrients));
        }
        const result: SteerablePyramidResult = {
          highpass,
          bands,
          lowpass,
        };
        if (reconstructed !== undefined) {
          result.reconstructed = reconstructed;
        }
        return result;
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    LPIFilter2D,
    anisotropic_diffusion,
    apply_hysteresis_threshold,
    bilateral_grid,
    butterworth,
    convolve,
    correlate,
    correlate_sparse,
    difference_of_gaussians,
    domain_transform,
    farid,
    farid_h,
    farid_v,
    fftconvolve,
    filter_forward,
    filter_inverse,
    frangi,
    gabor,
    gabor_kernel,
    gaussian,
    gaussian_iir,
    guided_filter,
    hessian,
    laplace,
    median,
    meijering,
    oaconvolve,
    permutohedral_filter,
    prewitt,
    prewitt_h,
    prewitt_v,
    rank_order,
    roberts,
    roberts_neg_diag,
    roberts_pos_diag,
    sato,
    scharr,
    scharr_h,
    scharr_v,
    sobel,
    sobel_h,
    sobel_v,
    steerable_pyramid,
    threshold_isodata,
    threshold_li,
    threshold_local,
    threshold_mean,
    threshold_minimum,
    threshold_multiotsu,
    threshold_niblack,
    threshold_otsu,
    threshold_sauvola,
    threshold_triangle,
    threshold_yen,
    uniform_filter,
    unsharp_mask,
    wiener,
    window,
    rank,
  };
}
