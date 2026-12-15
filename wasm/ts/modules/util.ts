import { createSeededRng } from '../helpers.js';
import {
  HeapNDArray,
  NDArray,
  allocTypedArray,
  asNDArray,
  callRawArrayOp,
  dtypeToCode,
  readOutputArray,
  translateWasmError,
  withInputBuffer,
  withWasmInput,
  withPooledVecDouble,
  withPooledVecInt,
} from '../ndarray.js';
import { AnyTypedArray, DTypeName, SlimCVWasmModule } from '../types.js';

export class FailedEstimationAccessError extends Error {
  constructor(message = 'Access to failed estimation result') {
    super(message);
    this.name = 'FailedEstimationAccessError';
  }
}

export type ArrayLikeInput = NDArray | HeapNDArray | AnyTypedArray | Uint8ClampedArray | any[];

export interface GridSlice {
  start: number | null;
  stop: number | null;
  step: number | null;
}

export interface CompareImagesOptions {
  method?: 'diff' | 'blend' | 'checkerboard';
  n_tiles?: [number, number] | readonly number[];
}

export interface MontageOptions {
  fill?: 'mean' | number | readonly number[] | NDArray;
  rescale_intensity?: boolean;
  grid_shape?: [number, number] | readonly number[] | null;
  padding_width?: number;
  channel_axis?: number | null;
}

export interface RandomNoiseOptions {
  mode?: 'gaussian' | 'localvar' | 'poisson' | 'salt' | 'pepper' | 's&p' | 'speckle';
  rng?: number | (() => number) | null;
  clip?: boolean;
  mean?: number;
  var?: number;
  amount?: number;
  salt_vs_pepper?: number;
  local_vars?: ArrayLikeInput;
}

const DTYPE_LIMITS: Record<DTypeName, [number | boolean, number | boolean]> = {
  bool: [false, true],
  uint8: [0, 255],
  int8: [-128, 127],
  uint16: [0, 65535],
  int16: [-32768, 32767],
  uint32: [0, 4294967295],
  int32: [-2147483648, 2147483647],
  uint64: [0, 18446744073709551615],
  int64: [-9223372036854775808, 9223372036854775807],
  float32: [-1, 1],
  float64: [-1, 1],
  complex64: [-1, 1],
  complex128: [-1, 1],
};

function resolveDTypeName(input: ArrayLikeInput | DTypeName): DTypeName {
  if (typeof input === 'string') {
    if (input in DTYPE_LIMITS) return input as DTypeName;
    throw new Error(`Unsupported dtype: ${input}`);
  }
  return asNDArray(input).dtype;
}

function sampleNormalArray(n: number, mean: number, std: number, rng: () => number): Float64Array {
  const out = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let u1 = rng();
    while (u1 <= 1e-15) u1 = rng();
    const u2 = rng();
    const mag = std * Math.sqrt(-2.0 * Math.log(u1));
    const z0 = mag * Math.cos(2.0 * Math.PI * u2) + mean;
    const z1 = mag * Math.sin(2.0 * Math.PI * u2) + mean;
    out[i++] = z0;
    if (i < n) out[i++] = z1;
  }
  return out;
}

function samplePoisson(lambda: number, rng: () => number): number {
  if (lambda <= 0) return 0;
  if (lambda < 30) {
    const l = Math.exp(-lambda);
    let k = 0;
    let p = 1.0;
    do {
      k += 1;
      p *= rng();
    } while (p > l);
    return k - 1;
  }
  const c = 0.767 - 3.36 / lambda;
  const beta = Math.PI / Math.sqrt(3.0 * lambda);
  const alpha = beta * lambda;
  const k = Math.log(c) - lambda - Math.log(beta);
  for (;;) {
    const u = rng();
    if (u <= 0 || u >= 1) continue;
    const x = (alpha - Math.log((1.0 - u) / u)) / beta;
    const n = Math.floor(x + 0.5);
    if (n < 0) continue;
    const v = rng();
    const y = alpha - beta * x;
    const lhs = y + Math.log(v / Math.pow(1.0 + Math.exp(y), 2));
    const rhs = k + n * Math.log(lambda) - lgamma(n + 1);
    if (lhs <= rhs) return n;
  }
}

function lgamma(z: number): number {
  const cof = [
    76.18009172947146, -86.50532032941677, 24.01409824083091,
    -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5,
  ];
  let x = z;
  let y = z;
  let tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; ++j) {
    y += 1;
    ser += cof[j] / y;
  }
  return -tmp + Math.log(2.5066282746310005 * ser / x);
}

export function createUtilModule(mod: SlimCVWasmModule) {
  function convert(image: ArrayLikeInput, target: DTypeName | null, force_copy = false): NDArray {
    const arr = asNDArray(image);
    if (target === null && (arr.dtype === 'float32' || arr.dtype === 'float64')) {
      return force_copy ? arr.copy() : arr;
    }
    const resolved = target ?? 'float64';
    if (arr.dtype === resolved) {
      return force_copy ? arr.copy() : arr;
    }
    return withWasmInput(mod, arr, (ptr, dt, sh) => {
      return readOutputArray(mod, mod.util_convert(ptr, dt, sh, dtypeToCode(resolved), 0));
    });
  }

  function img_as_bool(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'bool', force_copy);
  }

  function img_as_float(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, null, force_copy);
  }

  function img_as_float32(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'float32', force_copy);
  }

  function img_as_float64(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'float64', force_copy);
  }

  function img_as_int(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'int16', force_copy);
  }

  function img_as_ubyte(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'uint8', force_copy);
  }

  function img_as_uint(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'uint16', force_copy);
  }

  function dtype_limits(
    image: ArrayLikeInput | DTypeName,
    clip_negative = false,
  ): [number | boolean, number | boolean] {
    const dt = resolveDTypeName(image);
    const lim = DTYPE_LIMITS[dt];
    if (!lim) {
      throw new Error(`Unsupported dtype for dtype_limits: ${dt}`);
    }
    return clip_negative ? [0, lim[1]] : [lim[0], lim[1]];
  }

  function invert(image: ArrayLikeInput, signed_float = false, out?: NDArray): NDArray {
    const rawInvert = mod._slimcv_invert_raw;
    if (typeof rawInvert === 'function') {
      const arr = image instanceof HeapNDArray ? image : asNDArray(image);
      const dt = arr.dtype;
      if (dt !== 'complex64' && dt !== 'complex128') {
        const res = callRawArrayOp(mod, arr, dt, arr.shape, out, (inPtr, inDt, outPtr, _outDt, _meta, inArr) =>
          rawInvert.call(mod, inPtr, inDt, inArr.size, signed_float ? 1 : 0, outPtr),
        );
        if (res !== null) return res;
      }
    }
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) => {
        return readOutputArray(mod, mod.util_invert(ptr, dt, sh, Boolean(signed_float)), out);
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function compare_images(
    image0: ArrayLikeInput,
    image1: ArrayLikeInput,
    methodOrOptions: 'diff' | 'blend' | 'checkerboard' | CompareImagesOptions = 'diff',
    n_tiles: readonly number[] = [8, 8],
  ): NDArray {
    let method: 'diff' | 'blend' | 'checkerboard' = 'diff';
    let tiles: readonly number[] = n_tiles;
    if (typeof methodOrOptions === 'object' && methodOrOptions !== null) {
      method = methodOrOptions.method ?? 'diff';
      tiles = methodOrOptions.n_tiles ?? [8, 8];
    } else if (methodOrOptions !== undefined) {
      method = methodOrOptions;
    }
    const methodCode = method === 'diff' ? 0 : method === 'blend' ? 1 : method === 'checkerboard' ? 2 : -1;
    if (methodCode === -1) {
      throw new Error('Wrong value for `method`. Must be either "diff", "blend" or "checkerboard".');
    }
    const a0 = asNDArray(image0);
    const a1 = asNDArray(image1);
    if (a0.ndim !== a1.ndim || a0.shape.some((d, i) => d !== a1.shape[i])) {
      throw new Error('Images must have the same shape.');
    }
    const gridVals = [0, 0, 0, 0, 0, 0];
    if (methodCode === 2) {
      if (a0.ndim !== 2) {
        throw new Error('Images must be 2-dimensional to be compared with the checkerboard method.');
      }
      if (tiles.length !== 2) {
        throw new Error('n_tiles must have length 2');
      }
      const shapex = a0.shape[0];
      const shapey = a0.shape[1];
      const tx = Math.trunc(Number(tiles[0]));
      const ty = Math.trunc(Number(tiles[1]));
      const stepx = tx > 0 ? Math.trunc(shapex / tx) : 0;
      const stepy = ty > 0 ? Math.trunc(shapey / ty) : 0;
      if (stepx > 0 && stepy > 0 && tx > 0 && ty > 0) {
        gridVals[0] = shapex;
        gridVals[1] = shapey;
        gridVals[2] = stepx;
        gridVals[3] = stepy;
        gridVals[4] = tx;
        gridVals[5] = ty;
      } else {
        gridVals[0] = shapex;
        gridVals[1] = shapey;
      }
    }
    try {
      return withPooledVecDouble(mod, gridVals, (gridVec) =>
        withInputBuffer(mod, a0, (p0, dt0, sh0) =>
          withInputBuffer(mod, a1, (p1, dt1, sh1) =>
            readOutputArray(mod, mod.util_compare_images(p0, dt0, sh0, p1, dt1, sh1, methodCode, gridVec)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function crop(
    ar: ArrayLikeInput,
    crop_width: number | readonly number[] | readonly (readonly number[])[],
    copy = false,
    _order: 'C' | 'F' | 'A' | 'K' = 'K',
  ): NDArray {
    const arr = asNDArray(ar);
    const ndim = arr.ndim;
    const flatPairs = new Array<number>(ndim * 2);
    let allZero = true;
    if (typeof crop_width === 'number') {
      allZero = crop_width === 0;
      for (let i = 0; i < ndim; ++i) {
        flatPairs[2 * i] = crop_width;
        flatPairs[2 * i + 1] = crop_width;
      }
    } else if (Array.isArray(crop_width) && typeof crop_width[0] === 'number') {
      const nums = crop_width as readonly number[];
      if (nums.length === 1) {
        const w = nums[0];
        allZero = w === 0;
        for (let i = 0; i < ndim; ++i) {
          flatPairs[2 * i] = w;
          flatPairs[2 * i + 1] = w;
        }
      } else if (nums.length === 2) {
        const a = nums[0];
        const b = nums[1];
        allZero = a === 0 && b === 0;
        for (let i = 0; i < ndim; ++i) {
          flatPairs[2 * i] = a;
          flatPairs[2 * i + 1] = b;
        }
      } else {
        throw new Error(`crop_width has an invalid length: ${nums.length}`);
      }
    } else if (Array.isArray(crop_width)) {
      const nested = crop_width as readonly (readonly number[])[];
      if (nested.length === 1) {
        const a = nested[0][0];
        const b = nested[0][1];
        allZero = a === 0 && b === 0;
        for (let i = 0; i < ndim; ++i) {
          flatPairs[2 * i] = a;
          flatPairs[2 * i + 1] = b;
        }
      } else if (nested.length === ndim) {
        for (let i = 0; i < ndim; ++i) {
          const a = nested[i][0];
          const b = nested[i][1];
          if (a !== 0 || b !== 0) allZero = false;
          flatPairs[2 * i] = a;
          flatPairs[2 * i + 1] = b;
        }
      } else {
        throw new Error(`crop_width has an invalid length: ${nested.length}`);
      }
    } else {
      throw new Error('Invalid crop_width');
    }

    if (!copy && allZero) {
      return arr;
    }

    try {
      return withPooledVecDouble(mod, flatPairs, (pairsVec) =>
        withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.util_crop(ptr, dt, sh, pairsVec)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function slice_along_axes(
    image: ArrayLikeInput,
    slices: readonly (readonly [number, number])[],
    axes: readonly number[] | null = null,
    copy = false,
  ): NDArray {
    const arr = asNDArray(image);
    if (slices.length === 0) {
      return copy ? arr.copy() : arr;
    }
    const flatBounds: number[] = [];
    for (const [a, b] of slices) {
      flatBounds.push(a, b);
    }
    try {
      return withPooledVecDouble(mod, flatBounds, (boundsVec) =>
        withPooledVecInt(mod, axes ?? [], (axesVec) =>
          withInputBuffer(mod, arr, (ptr, dt, sh) =>
            readOutputArray(mod, mod.util_slice_along_axes(ptr, dt, sh, boundsVec, axesVec, axes !== null && axes !== undefined)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function view_as_blocks(arr_in: ArrayLikeInput, block_shape: readonly number[]): NDArray {
    const arr = asNDArray(arr_in);
    if (!Array.isArray(block_shape)) {
      throw new TypeError('block needs to be an array/tuple');
    }
    if (block_shape.some((b) => b <= 0)) {
      throw new Error("'block_shape' elements must be strictly positive");
    }
    if (block_shape.length !== arr.ndim) {
      throw new Error("'block_shape' must have the same length as 'arr_in.shape'");
    }
    for (let i = 0; i < arr.ndim; ++i) {
      if (arr.shape[i] % block_shape[i] !== 0) {
        throw new Error("'block_shape' is not compatible with 'arr_in'");
      }
    }
    try {
      return withPooledVecDouble(mod, block_shape, (blockVec) =>
        withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.util_view_as_blocks(ptr, dt, sh, blockVec)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function view_as_windows(
    arr_in: ArrayLikeInput,
    window_shape: number | readonly number[],
    step: number | readonly number[] = 1,
  ): NDArray {
    const arr = asNDArray(arr_in);
    const winArr = typeof window_shape === 'number'
      ? Array.from({ length: arr.ndim }, () => window_shape)
      : [...window_shape];
    if (winArr.length !== arr.ndim) {
      throw new Error('`window_shape` is incompatible with `arr_in.shape`');
    }
    const stepArr = typeof step === 'number'
      ? Array.from({ length: arr.ndim }, () => step)
      : [...step];
    if (stepArr.length !== arr.ndim) {
      throw new Error('`step` is incompatible with `arr_in.shape`');
    }
    if (stepArr.some((s) => s < 1)) {
      throw new Error('`step` must be >= 1');
    }
    for (let i = 0; i < arr.ndim; ++i) {
      if (winArr[i] < 1) throw new Error('`window_shape` is too small');
      if (winArr[i] > arr.shape[i]) throw new Error('`window_shape` is too large');
    }
    try {
      return withPooledVecDouble(mod, winArr, (winVec) =>
        withPooledVecDouble(mod, stepArr, (stepVec) =>
          withInputBuffer(mod, arr, (ptr, dt, sh) =>
            readOutputArray(mod, mod.util_view_as_windows(ptr, dt, sh, winVec, stepVec)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function label_points(coords: ArrayLikeInput, output_shape: readonly number[]): NDArray {
    const arr = asNDArray(coords);
    if (arr.ndim !== 2 || arr.shape[1] !== output_shape.length) {
      throw new Error('Dimensionality of points should match the output shape');
    }
    try {
      return withPooledVecDouble(mod, output_shape, (outShapeVec) =>
        withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.util_label_points(ptr, dt, sh, outShapeVec)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function map_array(
    input_arr: ArrayLikeInput,
    input_vals: ArrayLikeInput,
    output_vals: ArrayLikeInput,
    out: NDArray | null = null,
  ): NDArray {
    const inArr = asNDArray(input_arr);
    const keyArr = asNDArray(input_vals);
    const valArr = asNDArray(output_vals);
    if (out !== null && out !== undefined) {
      if (out.ndim !== inArr.ndim || out.shape.some((d, i) => d !== inArr.shape[i])) {
        throw new Error('If out array is provided, it should have the same shape as the input array.');
      }
    }
    const targetValArr = out && out.dtype !== valArr.dtype ? valArr.astype(out.dtype) : valArr;
    let res: NDArray;
    try {
      res = withInputBuffer(mod, inArr, (pIn, dtIn, shIn) =>
        withInputBuffer(mod, keyArr, (pKey, dtKey, shKey) =>
          withInputBuffer(mod, targetValArr, (pVal, dtVal, shVal) =>
            readOutputArray(mod, mod.util_map_array(pIn, dtIn, shIn, pKey, dtKey, shKey, pVal, dtVal, shVal)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
    if (out) {
      (out.data as any).set(res.data as any);
      return out;
    }
    return res;
  }

  function montage(
    arr_in: ArrayLikeInput,
    fillOrOptions: 'mean' | number | readonly number[] | NDArray | MontageOptions = 'mean',
    rescale_intensity = false,
    grid_shape: readonly number[] | null = null,
    padding_width = 0,
    options?: { channel_axis?: number | null },
  ): NDArray {
    let fill: 'mean' | number | readonly number[] | NDArray = 'mean';
    let rescale = rescale_intensity;
    let grid = grid_shape;
    let padding = padding_width;
    let channelAxis: number | null = options?.channel_axis ?? null;

    if (
      typeof fillOrOptions === 'object' &&
      fillOrOptions !== null &&
      !Array.isArray(fillOrOptions) &&
      !(fillOrOptions instanceof NDArray) &&
      !ArrayBuffer.isView(fillOrOptions)
    ) {
      const opts = fillOrOptions as MontageOptions;
      fill = opts.fill ?? 'mean';
      rescale = opts.rescale_intensity ?? false;
      grid = opts.grid_shape ?? null;
      padding = opts.padding_width ?? 0;
      channelAxis = opts.channel_axis ?? null;
    } else if (fillOrOptions !== undefined) {
      fill = fillOrOptions as 'mean' | number | readonly number[] | NDArray;
    }

    let arr = asNDArray(arr_in);
    if (channelAxis === null || channelAxis === undefined) {
      if (arr.ndim !== 3) {
        throw new Error('Input array has to be 3-dimensional for grayscale images, or 4-dimensional with a `channel_axis` specified.');
      }
      arr = arr.reshape(...arr.shape, 1);
    } else {
      if (arr.ndim !== 4) {
        throw new Error('Input array has to be 4-dimensional with a `channel_axis` specified.');
      }
      const normAxis = channelAxis < 0 ? arr.ndim + channelAxis : channelAxis;
      if (normAxis !== arr.ndim - 1) {
        arr = arr.moveaxis(normAxis, -1);
      }
    }

    const [nImages, nRows, nCols, nChan] = arr.shape;
    if (rescale) {
      arr = arr.copy();
      const tileStride = nRows * nCols * nChan;
      for (let imgIdx = 0; imgIdx < nImages; ++imgIdx) {
        const start = imgIdx * tileStride;
        let lo = Infinity;
        let hi = -Infinity;
        for (let k = 0; k < tileStride; ++k) {
          const v = Number((arr.data as any)[start + k]);
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        const [dtLo, dtHi] = dtype_limits(arr.dtype);
        const outLo = Number(dtLo);
        const outHi = Number(dtHi);
        if (hi > lo) {
          const scale = (outHi - outLo) / (hi - lo);
          for (let k = 0; k < tileStride; ++k) {
            const v = Number((arr.data as any)[start + k]);
            (arr.data as any)[start + k] = (v - lo) * scale + outLo;
          }
        }
      }
    }

    const [gridRows, gridCols] = grid
      ? [Math.trunc(grid[0]), Math.trunc(grid[1])]
      : [Math.ceil(Math.sqrt(nImages)), Math.ceil(Math.sqrt(nImages))];

    let fillArr: NDArray;
    if (fill === 'mean') {
      const sums = new Float64Array(nChan);
      const spatialCount = nImages * nRows * nCols;
      if (spatialCount > 0) {
        for (let i = 0; i < spatialCount; ++i) {
          for (let c = 0; c < nChan; ++c) {
            sums[c] += Number((arr.data as any)[i * nChan + c]);
          }
        }
        for (let c = 0; c < nChan; ++c) {
          sums[c] /= spatialCount;
        }
      }
      fillArr = NDArray.from(sums, [nChan]).astype(arr.dtype);
    } else if (typeof fill === 'number') {
      const vals = new Float64Array(nChan);
      vals.fill(fill);
      fillArr = NDArray.from(vals, [nChan]).astype(arr.dtype);
    } else {
      const tmp = asNDArray(Array.isArray(fill) ? [...fill] : (fill as any)).astype(arr.dtype);
      if (tmp.size === 1 && nChan > 1) {
        const vals = allocTypedArray(arr.dtype, nChan);
        (vals as any).fill((tmp.data as any)[0]);
        fillArr = new NDArray(vals, [nChan], arr.dtype);
      } else {
        fillArr = tmp.reshape(nChan);
      }
    }

    let out: NDArray;
    try {
      out = withInputBuffer(mod, arr, (pImg, dtImg, shImg) =>
        withInputBuffer(mod, fillArr, (pFill, dtFill, shFill) =>
          readOutputArray(mod, mod.util_montage(pImg, dtImg, shImg, pFill, dtFill, shFill, gridRows, gridCols, padding)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
    if (channelAxis === null || channelAxis === undefined) {
      return out.reshape(out.shape[0], out.shape[1]);
    }
    return out;
  }

  function random_noise(
    image: ArrayLikeInput,
    modeOrOptions: string | RandomNoiseOptions = 'gaussian',
    rng: number | (() => number) | null = null,
    clip = true,
    kwargs: Record<string, any> = {},
  ): NDArray {
    let mode = 'gaussian';
    let seed = rng;
    let doClip = clip;
    let opts: Record<string, any> = { ...kwargs };
    if (typeof modeOrOptions === 'object' && modeOrOptions !== null) {
      mode = (modeOrOptions.mode ?? 'gaussian').toLowerCase();
      seed = modeOrOptions.rng ?? null;
      doClip = modeOrOptions.clip ?? true;
      opts = { ...modeOrOptions, ...opts };
    } else {
      mode = String(modeOrOptions).toLowerCase();
    }

    const srcArr = asNDArray(image);
    const unsigned = srcArr.dtype === 'uint8' || srcArr.dtype === 'uint16' || srcArr.dtype === 'uint32' || srcArr.dtype === 'bool';
    const f64 = img_as_float64(srcArr, false);
    const data = f64.data as Float64Array;
    let minVal = Infinity;
    for (let i = 0; i < data.length; ++i) {
      if (data[i] < minVal) minVal = data[i];
    }
    const low = unsigned || minVal >= 0 ? 0.0 : -1.0;
    const rand = createSeededRng(seed);

    let result: NDArray;
    if (mode === 'gaussian' || mode === 'speckle') {
      const mean = Number(opts.mean ?? 0.0);
      const variance = Number(opts.var ?? 0.01);
      if (variance < 0) throw new Error('var must be >= 0');
      const noise = sampleNormalArray(f64.size, mean, Math.sqrt(variance), rand);
      const noiseArr = new NDArray(noise, f64.shape, 'float64');
      try {
        result = withInputBuffer(mod, f64, (pImg, _dt1, sh) =>
          withInputBuffer(mod, noiseArr, (pNoise) =>
            readOutputArray(mod, mod.util_random_noise_normal(pImg, sh, pNoise, mode === 'speckle')),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    } else if (mode === 'localvar') {
      const localVarsInput = opts.local_vars;
      if (!localVarsInput) throw new Error('localvar mode requires local_vars');
      const lv = img_as_float64(localVarsInput);
      if (lv.size !== f64.size) throw new Error('local_vars shape must match image');
      const lvData = lv.data as Float64Array;
      const noise = sampleNormalArray(f64.size, 0.0, 1.0, rand);
      for (let i = 0; i < noise.length; ++i) {
        if (lvData[i] < 0) throw new Error('local_vars must be non-negative');
        noise[i] *= Math.sqrt(lvData[i]);
      }
      const noiseArr = new NDArray(noise, f64.shape, 'float64');
      try {
        result = withInputBuffer(mod, f64, (pImg, _dt1, sh) =>
          withInputBuffer(mod, noiseArr, (pNoise) =>
            readOutputArray(mod, mod.util_random_noise_normal(pImg, sh, pNoise, false)),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    } else if (mode === 's&p' || mode === 'salt' || mode === 'pepper') {
      const p = Number(opts.amount ?? 0.05);
      const q = mode === 'salt' ? 1.0 : mode === 'pepper' ? 0.0 : Number(opts.salt_vs_pepper ?? 0.5);
      if (p < 0 || p > 1 || q < 0 || q > 1) {
        throw new Error('amount and salt_vs_pepper must be in [0, 1]');
      }
      const flipped = p === 0 || p === 1 ? null : Float64Array.from({ length: f64.size }, () => rand());
      const salted = q === 0 || q === 1 ? null : Float64Array.from({ length: f64.size }, () => rand());
      const runImpulse = (pImg: number, sh: any, pFlip: number, pSalt: number) =>
        readOutputArray(mod, mod.util_random_noise_impulse(pImg, sh, pFlip, p, pSalt, q, low));
      try {
        if (flipped && salted) {
          result = withInputBuffer(mod, f64, (pImg, _dt, sh) =>
            withInputBuffer(mod, new NDArray(flipped, f64.shape, 'float64'), (pFlip) =>
              withInputBuffer(mod, new NDArray(salted, f64.shape, 'float64'), (pSalt) =>
                runImpulse(pImg, sh, pFlip, pSalt),
              ),
            ),
          );
        } else if (flipped) {
          result = withInputBuffer(mod, f64, (pImg, _dt, sh) =>
            withInputBuffer(mod, new NDArray(flipped, f64.shape, 'float64'), (pFlip) =>
              runImpulse(pImg, sh, pFlip, 0),
            ),
          );
        } else if (salted) {
          result = withInputBuffer(mod, f64, (pImg, _dt, sh) =>
            withInputBuffer(mod, new NDArray(salted, f64.shape, 'float64'), (pSalt) =>
              runImpulse(pImg, sh, 0, pSalt),
            ),
          );
        } else {
          result = withInputBuffer(mod, f64, (pImg, _dt, sh) => runImpulse(pImg, sh, 0, 0));
        }
      } catch (err) {
        throw translateWasmError(mod, err);
      }
      return result;
    } else if (mode === 'poisson') {
      const uniq = new Set<number>();
      for (let i = 0; i < data.length; ++i) uniq.add(data[i]);
      const vals = Math.pow(2, Math.ceil(Math.log2(Math.max(2, uniq.size))));
      const out = new Float64Array(data.length);
      for (let i = 0; i < data.length; ++i) {
        const v = data[i];
        const lam = Math.abs(v) * vals;
        const p = samplePoisson(lam, rand) / vals;
        out[i] = v < 0 ? -p : p;
      }
      result = new NDArray(out, f64.shape, 'float64');
    } else {
      throw new Error(`Unsupported random_noise mode: ${mode}`);
    }

    if (doClip) {
      const outData = result.data as Float64Array;
      for (let i = 0; i < outData.length; ++i) {
        if (outData[i] < low) outData[i] = low;
        else if (outData[i] > 1.0) outData[i] = 1.0;
      }
    }
    return result;
  }

  function regular_grid(ar_shape: readonly number[], n_points: number): GridSlice[] {
    try {
      return withPooledVecDouble(mod, ar_shape, (shVec) => {
        const rawVec = mod.util_regular_grid(shVec, n_points);
        try {
          const out: GridSlice[] = [];
          const n = rawVec.size();
          for (let i = 0; i + 2 < n; i += 3) {
            const isStrided = rawVec.get(i) !== 0;
            if (!isStrided) {
              out.push({ start: null, stop: null, step: null });
            } else {
              out.push({ start: rawVec.get(i + 1), stop: null, step: rawVec.get(i + 2) });
            }
          }
          return out;
        } finally {
          rawVec.delete();
        }
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function regular_seeds(
    ar_shape: readonly number[],
    n_points: number,
    dtype: DTypeName | 'int' = 'int32',
  ): NDArray {
    const dt: DTypeName = dtype === 'int' ? 'int32' : dtype;
    try {
      return withPooledVecDouble(mod, ar_shape, (shVec) =>
        readOutputArray(mod, mod.util_regular_seeds(shVec, n_points, dtypeToCode(dt))),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function unique_rows(ar: ArrayLikeInput): NDArray {
    const arr = asNDArray(ar);
    if (arr.ndim !== 2) {
      throw new Error(`unique_rows() only makes sense for 2D arrays, got ${arr.ndim}`);
    }
    return withWasmInput(mod, arr, (ptr, dt, sh) =>
      readOutputArray(mod, mod.util_unique_rows(ptr, dt, sh)),
    );
  }

  function alpha_composite(dst: ArrayLikeInput, src: ArrayLikeInput): NDArray {
    const d = asNDArray(dst);
    const s = asNDArray(src);
    try {
      return withInputBuffer(mod, d, (dp, ddt, dsh) =>
        withInputBuffer(mod, s, (sp, sdt, ssh) => {
          const out = mod.exposed_alpha_composite(dp, ddt, dsh, sp, sdt, ssh);
          try {
            return readOutputArray(mod, out);
          } finally {
            out.delete?.();
          }
        }),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  const DIHEDRAL_MAP: Record<string, number> = {
    identity: 1,
    flip_h: 2,
    rotate_180: 3,
    flip_v: 4,
    transpose: 5,
    rotate_90_cw: 6,
    transverse: 7,
    rotate_270_cw: 8,
  };

  function orient_2d(image: ArrayLikeInput, op: number | string): NDArray {
    const code = typeof op === 'number' ? op : DIHEDRAL_MAP[op];
    if (code === undefined) {
      throw new Error(`Unsupported orient_2d op: ${String(op)}`);
    }
    const arr = asNDArray(image);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) => {
        const out = mod.exposed_orient_2d(ptr, dt, sh, code);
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

  function band_stats(
    image: ArrayLikeInput,
    mask: ArrayLikeInput | null = null,
    options: { channel_axis?: number | null } = {},
  ) {
    const arr = asNDArray(image);
    const hasCA = options.channel_axis !== undefined ? options.channel_axis !== null : arr.shape.length >= 3;
    const ca = options.channel_axis ?? -1;
    try {
      const mat = withInputBuffer(mod, arr, (ip, idt, ish) => {
        const run = (mp: number, mdt: number, msh: any) => {
          const out = mod.exposed_band_stats(ip, idt, ish, mp, mdt, msh, hasCA, ca);
          try {
            return readOutputArray(mod, out);
          } finally {
            out.delete?.();
          }
        };
        if (mask === null) {
          return withPooledVecDouble(mod, [], (empty) => run(0, 0, empty));
        }
        return withInputBuffer(mod, asNDArray(mask), (mp, mdt, msh) => run(mp, mdt, msh));
      });
      const ch = mat.shape[0];
      const d = mat.data as Float64Array;
      const col = (k: number) => Array.from({ length: ch }, (_, c) => d[c * 9 + k]);
      return {
        count: col(0),
        min: col(1),
        max: col(2),
        sum: col(3),
        sum2: col(4),
        mean: col(5),
        var: col(6),
        stddev: col(7),
        rms: col(8),
      };
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    FailedEstimationAccessError,
    alpha_composite,
    band_stats,
    compare_images,
    crop,
    dtype_limits,
    img_as_bool,
    img_as_float,
    img_as_float32,
    img_as_float64,
    img_as_int,
    img_as_ubyte,
    img_as_uint,
    invert,
    label_points,
    map_array,
    montage,
    orient_2d,
    random_noise,
    regular_grid,
    regular_seeds,
    slice_along_axes,
    unique_rows,
    view_as_blocks,
    view_as_windows,
  };
}
