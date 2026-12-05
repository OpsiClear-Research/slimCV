import {
  NDArray,
  allocTypedArray,
  asNDArray,
  readOutputArray,
  toVecDouble,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
} from '../ndarray.js';
import { AnyTypedArray, SlimCVWasmModule } from '../types.js';

export type ArrayLikeInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export interface RollingBallOptions {
  radius?: number;
  kernel?: ArrayLikeInput | null;
  nansafe?: boolean;
  workers?: number | null;
}

export interface DenoiseBilateralOptions {
  win_size?: number | null;
  sigma_color?: number | null;
  sigma_spatial?: number;
  bins?: number;
  mode?: string;
  cval?: number;
  channel_axis?: number | null;
}

export interface DenoiseNlMeansOptions {
  patch_size?: number;
  patch_distance?: number;
  h?: number;
  fast_mode?: boolean;
  sigma?: number;
  preserve_range?: boolean;
  channel_axis?: number | null;
}

export interface DenoiseTvBregmanOptions {
  weight?: number;
  max_num_iter?: number;
  eps?: number;
  isotropic?: boolean;
  channel_axis?: number | null;
}

export interface DenoiseTvChambolleOptions {
  weight?: number;
  eps?: number;
  max_num_iter?: number;
  channel_axis?: number | null;
}

export interface DenoiseWaveletOptions {
  sigma?: number | null;
  wavelet?: string;
  mode?: 'soft' | 'hard';
  wavelet_levels?: number | null;
  convert2ycbcr?: boolean;
  method?: 'BayesShrink' | 'VisuShrink';
  rescale_sigma?: boolean;
  channel_axis?: number | null;
}

export interface EstimateSigmaOptions {
  average_sigmas?: boolean;
  channel_axis?: number | null;
}

export interface InpaintBiharmonicOptions {
  split_into_regions?: boolean;
  channel_axis?: number | null;
}

export interface RichardsonLucyOptions {
  num_iter?: number;
  clip?: boolean;
  filter_epsilon?: number | null;
}

export interface UnwrapPhaseOptions {
  wrap_around?: boolean;
  rng?: number | null;
}

export interface WienerOptions {
  reg?: ArrayLikeInput | null;
  is_real?: boolean;
  clip?: boolean;
}

export interface UnsupervisedWienerOptions {
  reg?: ArrayLikeInput | null;
  user_params?: {
    max_num_iter?: number;
    min_num_iter?: number;
    burnin?: number;
    threshold?: number;
  } | null;
  is_real?: boolean;
  clip?: boolean;
  rng?: number | null;
}

export interface CycleSpinOptions {
  shift_steps?: number | number[];
  func_kw?: Record<string, any> | null;
  workers?: number | null;
  channel_axis?: number | null;
}

export interface DenoiseInvariantOptions {
  stride?: number;
  masks?: any[] | null;
  denoiser_kwargs?: Record<string, any> | null;
}

export interface CalibrateDenoiserOptions {
  stride?: number;
  approximate_loss?: boolean;
  extra_output?: boolean;
}

function imgAsFloat(arr: NDArray): NDArray {
  if (arr.dtype === 'float32' || arr.dtype === 'float64') {
    return arr;
  }
  const n = arr.size;
  const out = new Float64Array(n);
  if (arr.dtype === 'bool') {
    for (let i = 0; i < n; ++i) out[i] = (arr.data as Uint8Array)[i] ? 1.0 : 0.0;
    return new NDArray(out, arr.shape, 'float64');
  }
  let maxVal = 1.0;
  let signed = false;
  switch (arr.dtype) {
    case 'uint8': maxVal = 255.0; break;
    case 'int8': maxVal = 127.0; signed = true; break;
    case 'uint16': maxVal = 65535.0; break;
    case 'int16': maxVal = 32767.0; signed = true; break;
    case 'uint32': maxVal = 4294967295.0; break;
    case 'int32': maxVal = 2147483647.0; signed = true; break;
    case 'uint64': maxVal = 18446744073709551615.0; break;
    case 'int64': maxVal = 9223372036854775807.0; signed = true; break;
  }
  const inv = 1.0 / maxVal;
  for (let i = 0; i < n; ++i) {
    const v = Number((arr.data as any)[i]) * inv;
    out[i] = signed && v < -1.0 ? -1.0 : v;
  }
  return new NDArray(out, arr.shape, 'float64');
}

function normalizeChannelAxis(channelAxis: number | null | undefined, ndim: number): number | null {
  if (channelAxis === null || channelAxis === undefined) return null;
  const ax = channelAxis < 0 ? ndim + channelAxis : channelAxis;
  if (ax < 0 || ax >= ndim) {
    throw new Error(`channel_axis ${channelAxis} is out of bounds for array of dimension ${ndim}`);
  }
  return ax;
}

function rgbToYcbcr(arr: NDArray): NDArray {
  if (arr.ndim < 3 || arr.shape[arr.ndim - 1] !== 3) {
    throw new Error('convert2ycbcr requires last axis of size 3');
  }
  const n = arr.size;
  const out = allocTypedArray(arr.dtype, n);
  const src = arr.data;
  for (let i = 0; i < n; i += 3) {
    const r = Number((src as any)[i]) * 255.0;
    const g = Number((src as any)[i + 1]) * 255.0;
    const b = Number((src as any)[i + 2]) * 255.0;
    (out as any)[i] = 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0;
    (out as any)[i + 1] = 128.0 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255.0;
    (out as any)[i + 2] = 128.0 + (112.0 * r - 93.786 * g - 18.214 * b) / 255.0;
  }
  return new NDArray(out, arr.shape, arr.dtype);
}

function ycbcrToRgb(arr: NDArray): NDArray {
  const n = arr.size;
  const out = allocTypedArray(arr.dtype, n);
  const src = arr.data;
  for (let i = 0; i < n; i += 3) {
    const y = Number((src as any)[i]) - 16.0;
    const cb = Number((src as any)[i + 1]) - 128.0;
    const cr = Number((src as any)[i + 2]) - 128.0;
    const r = (1.1643835616438356 * y + 1.5960267857142856 * cr) / 255.0;
    const g = (1.1643835616438356 * y - 0.39176229009491365 * cb - 0.8129676472377708 * cr) / 255.0;
    const b = (1.1643835616438356 * y + 2.017232142857143 * cb) / 255.0;
    (out as any)[i] = Math.min(1.0, Math.max(0.0, r));
    (out as any)[i + 1] = Math.min(1.0, Math.max(0.0, g));
    (out as any)[i + 2] = Math.min(1.0, Math.max(0.0, b));
  }
  return new NDArray(out, arr.shape, arr.dtype);
}

function cartesianProduct<T>(arrays: T[][]): T[][] {
  let res: T[][] = [[]];
  for (const arr of arrays) {
    const next: T[][] = [];
    for (const prefix of res) {
      for (const item of arr) next.push([...prefix, item]);
    }
    res = next;
  }
  return res;
}

export function createRestorationModule(mod: SlimCVWasmModule) {
  function withChannelAxis(
    image: NDArray,
    channelAxis: number | null | undefined,
    run: (image: NDArray, multichannel: boolean) => NDArray,
  ): NDArray {
    const ax = normalizeChannelAxis(channelAxis, image.ndim);
    const moveChannel = ax !== null && ax !== image.ndim - 1;
    const prepared = moveChannel ? image.moveaxis(ax, -1) : image;
    try {
      const out = run(prepared, ax !== null);
      return moveChannel ? out.moveaxis(-1, ax) : out;
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function ball_kernel(radius: number, ndim: number): NDArray {
    try {
      return readOutputArray(mod, mod.restoration_ball_kernel(radius, ndim));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function ellipsoid_kernel(shape: number[], intensity: number): NDArray {
    const vec = toVecDouble(mod, shape);
    try {
      return readOutputArray(mod, mod.restoration_ellipsoid_kernel(vec, intensity));
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vec.delete();
    }
  }

  function rolling_ball(image: ArrayLikeInput, options: RollingBallOptions = {}): NDArray {
    const {
      radius = 100,
      kernel = null,
      nansafe = false,
      workers = null,
    } = options;
    const w = workers === null || workers === undefined ? 0 : workers;
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iShape) =>
        withOptionalInputBuffer(mod, kernel, (kPtr, kDt, kShape, kArr) => {
          const out = mod.restoration_rolling_ball(
            iPtr, iDt, iShape,
            kArr !== null, kPtr, kDt, kShape,
            radius, nansafe, w,
          );
          return readOutputArray(mod, out);
        }),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function denoise_bilateral(image: ArrayLikeInput, options: DenoiseBilateralOptions = {}): NDArray {
    const {
      win_size = null,
      sigma_color = null,
      sigma_spatial = 1,
      bins = 10000,
      mode = 'constant',
      cval = 0,
      channel_axis = null,
    } = options;
    return withChannelAxis(imgAsFloat(asNDArray(image)), channel_axis, (prepared, multichannel) =>
      withInputBuffer(mod, prepared, (ptr, dt, shape) =>
        readOutputArray(
          mod,
          mod.restoration_denoise_bilateral(
            ptr, dt, shape,
            win_size ?? -1,
            sigma_color !== null && sigma_color !== undefined,
            sigma_color ?? 0.0,
            sigma_spatial,
            bins,
            mode,
            cval,
            multichannel,
          ),
        ),
      ),
    );
  }

  function denoise_nl_means(image: ArrayLikeInput, options: DenoiseNlMeansOptions = {}): NDArray {
    const {
      patch_size = 7,
      patch_distance = 11,
      h = 0.1,
      fast_mode = true,
      sigma = 0.0,
      preserve_range = false,
      channel_axis = null,
    } = options;
    void fast_mode;
    let arr = asNDArray(image);
    if (!preserve_range) {
      arr = imgAsFloat(arr);
    } else if (arr.dtype !== 'float32' && arr.dtype !== 'float64') {
      arr = arr.astype('float64');
    }
    return withChannelAxis(arr, channel_axis, (prepared, multichannel) => {
      const spatialRank = prepared.ndim - (multichannel ? 1 : 0);
      return withInputBuffer(mod, prepared, (ptr, dt, shape) =>
        readOutputArray(
          mod,
          mod.restoration_denoise_nl_means(
            ptr, dt, shape,
            spatialRank, patch_size, patch_distance, h, sigma,
          ),
        ),
      );
    });
  }

  function denoise_tv_bregman(image: ArrayLikeInput, options: DenoiseTvBregmanOptions = {}): NDArray {
    const {
      weight = 5.0,
      max_num_iter = 100,
      eps = 0.001,
      isotropic = true,
      channel_axis = null,
    } = options;
    return withChannelAxis(imgAsFloat(asNDArray(image)), channel_axis, (prepared, multichannel) =>
      withInputBuffer(mod, prepared, (ptr, dt, shape) =>
        readOutputArray(
          mod,
          mod.restoration_denoise_tv_bregman(
            ptr, dt, shape,
            weight, max_num_iter, eps, isotropic, multichannel,
          ),
        ),
      ),
    );
  }

  function denoise_tv_chambolle(image: ArrayLikeInput, options: DenoiseTvChambolleOptions = {}): NDArray {
    const {
      weight = 0.1,
      eps = 0.0002,
      max_num_iter = 200,
      channel_axis = null,
    } = options;
    return withChannelAxis(imgAsFloat(asNDArray(image)), channel_axis, (prepared, multichannel) =>
      withInputBuffer(mod, prepared, (ptr, dt, shape) =>
        readOutputArray(
          mod,
          mod.restoration_denoise_tv_chambolle(
            ptr, dt, shape,
            weight, eps, max_num_iter, multichannel,
          ),
        ),
      ),
    );
  }

  function denoise_wavelet(image: ArrayLikeInput, options: DenoiseWaveletOptions = {}): NDArray {
    const {
      sigma = null,
      wavelet = 'db1',
      mode = 'soft',
      wavelet_levels = null,
      convert2ycbcr = false,
      method = 'BayesShrink',
      rescale_sigma = true,
      channel_axis = null,
    } = options;
    void rescale_sigma;
    if (wavelet !== 'haar' && wavelet !== 'db1' && wavelet !== 'db2') {
      throw new Error(`Unsupported wavelet '${wavelet}'; expected 'haar', 'db1', or 'db2'`);
    }
    if (mode !== 'soft' && mode !== 'hard') {
      throw new Error(`Unsupported wavelet threshold mode '${mode}'`);
    }
    if (method !== 'BayesShrink' && method !== 'VisuShrink') {
      throw new Error(`Unsupported wavelet threshold method '${method}'`);
    }

    let arr = imgAsFloat(asNDArray(image));
    const ax = normalizeChannelAxis(channel_axis, arr.ndim);
    if (ax !== null && ax !== arr.ndim - 1) {
      arr = arr.moveaxis(ax, -1);
    }
    if (convert2ycbcr) {
      arr = rgbToYcbcr(arr);
    }
    const spatialRank = arr.ndim - (ax !== null ? 1 : 0);
    const filterLength = wavelet === 'db2' ? 4 : 2;
    const minDim = Math.min(...arr.shape.slice(0, spatialRank));
    const maxLevel = Math.max(0, Math.floor(Math.log2(Math.max(1, Math.floor(minDim / (filterLength - 1))))));
    const levels = wavelet_levels ?? Math.max(maxLevel - 3, 1);

    let out: NDArray;
    if (levels === 0) {
      out = arr.copy();
    } else {
      try {
        out = withInputBuffer(mod, arr, (ptr, dt, shape) =>
          readOutputArray(
            mod,
            mod.restoration_denoise_wavelet(
              ptr, dt, shape,
              spatialRank, filterLength, levels,
              sigma ?? 0.0, sigma === null || sigma === undefined,
              mode === 'soft', method === 'BayesShrink',
            ),
          ),
        );
      } catch (err) {
        const msg = translateWasmError(mod, err).message;
        // Constant image has automatic sigma=0; return copy matching scikit-image.
        if (sigma === null && msg.includes('denoise_wavelet failed')) {
          out = arr.copy();
        } else {
          throw translateWasmError(mod, err);
        }
      }
    }

    if (convert2ycbcr) {
      out = ycbcrToRgb(out);
    }
    if (ax !== null && ax !== arr.ndim - 1) {
      out = out.moveaxis(-1, ax);
    }
    return out;
  }

  function estimate_sigma(image: ArrayLikeInput, options: EstimateSigmaOptions = {}): number | number[] {
    const { average_sigmas = false, channel_axis = null } = options;
    let arr = asNDArray(image);
    if (arr.dtype !== 'float32' && arr.dtype !== 'float64') {
      arr = imgAsFloat(arr);
    }
    const ax = normalizeChannelAxis(channel_axis, arr.ndim);
    if (ax !== null && ax !== arr.ndim - 1) {
      arr = arr.moveaxis(ax, -1);
    }
    const spatialRank = arr.ndim - (ax !== null ? 1 : 0);
    try {
      const vec = withInputBuffer(mod, arr, (ptr, dt, shape) =>
        mod.restoration_estimate_sigma(ptr, dt, shape, spatialRank, ax !== null),
      );
      const vals: number[] = [];
      try {
        for (let i = 0; i < vec.size(); ++i) vals.push(vec.get(i));
      } finally {
        vec.delete();
      }
      if (ax === null) return vals[0];
      if (average_sigmas) {
        return vals.reduce((a, b) => a + b, 0) / vals.length;
      }
      return vals;
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function inpaint_biharmonic(
    image: ArrayLikeInput,
    mask: ArrayLikeInput,
    options: InpaintBiharmonicOptions = {},
  ): NDArray {
    const { split_into_regions = false, channel_axis = null } = options;
    void split_into_regions;
    return withChannelAxis(imgAsFloat(asNDArray(image)), channel_axis, (prepared) =>
      withInputBuffer(mod, prepared, (iPtr, iDt, iShape) =>
        withInputBuffer(mod, mask, (mPtr, mDt, mShape) =>
          readOutputArray(
            mod,
            mod.restoration_inpaint_biharmonic(iPtr, iDt, iShape, mPtr, mDt, mShape),
          ),
        ),
      ),
    );
  }

  function richardson_lucy(
    image: ArrayLikeInput,
    psf: ArrayLikeInput,
    options: RichardsonLucyOptions = {},
  ): NDArray {
    const { num_iter = 50, clip = true, filter_epsilon = null } = options;
    const imgArr = asNDArray(image);
    const psfArr = asNDArray(psf);
    try {
      return withInputBuffer(mod, imgArr, (iPtr, iDt, iShape) =>
        withInputBuffer(mod, psfArr, (pPtr, pDt, pShape) =>
          readOutputArray(
            mod,
            mod.restoration_richardson_lucy(
              iPtr, iDt, iShape,
              pPtr, pDt, pShape,
              num_iter, clip, filter_epsilon ?? 0.0,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function unwrap_phase(image: ArrayLikeInput, options: UnwrapPhaseOptions = {}): NDArray {
    const { wrap_around = false, rng = null } = options;
    void wrap_around;
    const arr = asNDArray(image);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, shape) =>
        readOutputArray(mod, mod.restoration_unwrap_phase(ptr, dt, shape, rng === null)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function wiener(
    image: ArrayLikeInput,
    psf: ArrayLikeInput,
    balance: number,
    options: WienerOptions = {},
  ): NDArray {
    const { reg = null, is_real = true, clip = true } = options;
    void is_real;
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iShape) =>
        withInputBuffer(mod, psf, (pPtr, pDt, pShape) =>
          withOptionalInputBuffer(mod, reg, (rPtr, rDt, rShape, rArr) =>
            readOutputArray(
              mod,
              mod.restoration_wiener(
                iPtr, iDt, iShape,
                pPtr, pDt, pShape,
                balance,
                rArr !== null, rPtr, rDt, rShape,
                clip,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function unsupervised_wiener(
    image: ArrayLikeInput,
    psf: ArrayLikeInput,
    options: UnsupervisedWienerOptions = {},
  ): [NDArray, { noise: number[]; prior: number[] }] {
    const {
      reg = null,
      user_params = null,
      is_real = true,
      clip = true,
      rng = null,
    } = options;
    void is_real;
    const params = user_params ?? {};
    const maxNumIter = params.max_num_iter ?? 200;
    const minNumIter = params.min_num_iter ?? 30;
    const burnin = params.burnin ?? 15;
    const threshold = params.threshold ?? 1e-4;
    const hasSeed = rng !== null && rng !== undefined;
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iShape) =>
        withInputBuffer(mod, psf, (pPtr, pDt, pShape) =>
          withOptionalInputBuffer(mod, reg, (rPtr, rDt, rShape, rArr) => {
            const res = mod.restoration_unsupervised_wiener(
              iPtr, iDt, iShape,
              pPtr, pDt, pShape,
              rArr !== null, rPtr, rDt, rShape,
              maxNumIter, minNumIter, burnin, threshold, clip,
              hasSeed, rng ?? 0,
            );
            try {
              const outImg = readOutputArray(mod, res.image);
              const noiseVec = res.noise;
              const priorVec = res.prior;
              const noise: number[] = [];
              const prior: number[] = [];
              try {
                for (let i = 0; i < noiseVec.size(); ++i) noise.push(noiseVec.get(i));
                for (let i = 0; i < priorVec.size(); ++i) prior.push(priorVec.get(i));
              } finally {
                noiseVec.delete();
                priorVec.delete();
              }
              return [outImg, { noise, prior }] as [NDArray, { noise: number[]; prior: number[] }];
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

  function rollArray(arr: NDArray, shifts: number[]): NDArray {
    const vec = toVecDouble(mod, shifts);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, shape) =>
        readOutputArray(mod, mod.restoration_roll(ptr, dt, shape, vec)),
      );
    } finally {
      vec.delete();
    }
  }

  function cycle_spin(
    x: ArrayLikeInput,
    func: (img: NDArray, kw?: Record<string, any>) => ArrayLikeInput,
    max_shifts: number | number[],
    options: CycleSpinOptions = {},
  ): NDArray {
    const {
      shift_steps = 1,
      func_kw = null,
      workers = null,
      channel_axis = null,
    } = options;
    void workers;

    let arr = asNDArray(x);
    const ax = normalizeChannelAxis(channel_axis, arr.ndim);
    if (ax !== null && ax !== arr.ndim - 1) {
      arr = arr.moveaxis(ax, -1);
    }
    const multichannel = ax !== null;
    const ndim = arr.ndim;

    const expandShifts = (val: number | number[], pad: number, name: string): number[] => {
      if (typeof val === 'number') {
        const res = new Array<number>(ndim).fill(val);
        if (multichannel) res[ndim - 1] = pad;
        return res;
      }
      if (multichannel && val.length === ndim - 1) {
        return [...val, pad];
      }
      if (val.length !== ndim) {
        throw new Error(`${name} should have length ndim`);
      }
      return [...val];
    };

    const limits = expandShifts(max_shifts, 0, 'max_shifts');
    const steps = expandShifts(shift_steps, 1, 'shift_steps');
    if (steps.some((s) => s < 1)) {
      throw new Error('shift_steps must all be >= 1');
    }
    if (multichannel && limits[ndim - 1] !== 0) {
      throw new Error('Multichannel cycle spinning should not have shifts along the last axis.');
    }

    const ranges: number[][] = [];
    for (let d = 0; d < ndim; ++d) {
      const r: number[] = [];
      for (let v = 0; v <= limits[d]; v += steps[d]) r.push(v);
      ranges.push(r);
    }
    const shiftsList = cartesianProduct(ranges);
    if (shiftsList.length === 0) {
      throw new Error('Empty shift grid in cycle_spin');
    }

    let accum: Float64Array | null = null;
    let outShape: number[] = arr.shape;
    let outDtype = arr.dtype;
    const kw = func_kw ?? {};

    for (const shift of shiftsList) {
      const shifted = rollArray(arr, shift);
      const res = asNDArray(func(shifted, kw));
      const invShift = shift.map((s) => -s);
      const aligned = rollArray(res, invShift);
      if (accum === null) {
        outShape = aligned.shape;
        outDtype = aligned.dtype === 'float32' ? 'float32' : 'float64';
        accum = new Float64Array(aligned.size);
      }
      for (let i = 0; i < aligned.size; ++i) {
        accum[i] += Number((aligned.data as any)[i]);
      }
    }

    const count = shiftsList.length;
    const finalBuf = allocTypedArray(outDtype, accum!.length);
    for (let i = 0; i < accum!.length; ++i) {
      (finalBuf as any)[i] = accum![i] / count;
    }
    let result = new NDArray(finalBuf, outShape, outDtype);
    if (ax !== null && ax !== arr.ndim - 1) {
      result = result.moveaxis(-1, ax);
    }
    return result;
  }

  function denoise_invariant(
    image: ArrayLikeInput,
    denoise_function: (img: NDArray, kw?: Record<string, any>) => ArrayLikeInput,
    options: DenoiseInvariantOptions = {},
  ): NDArray {
    const {
      stride = 4,
      masks = null,
      denoiser_kwargs = null,
    } = options;
    const kw = denoiser_kwargs ?? {};
    const img = imgAsFloat(asNDArray(image));
    const spatialRank = img.ndim - (kw.channel_axis !== null && kw.channel_axis !== undefined ? 1 : 0);
    if (spatialRank <= 0 || stride <= 0) {
      throw new Error('denoise_invariant requires positive spatial rank and stride');
    }

    const interp = withInputBuffer(mod, img, (ptr, dt, shape) =>
      readOutputArray(mod, mod.restoration_interpolate(ptr, dt, shape, spatialRank)),
    );

    const outDtype = img.dtype === 'float32' ? 'float32' : 'float64';
    const outBuf = allocTypedArray(outDtype, img.size);
    const out = new NDArray(outBuf, img.shape, outDtype);

    const strides = img.strides;
    const total = img.size;

    if (masks !== null && masks !== undefined) {
      for (const mask of masks) {
        const maskArr = asNDArray(mask);
        const maskedInput = img.copy();
        for (let i = 0; i < total; ++i) {
          if (Number((maskArr.data as any)[i]) !== 0) {
            (maskedInput.data as any)[i] = Number((interp.data as any)[i]);
          }
        }
        const denoised = asNDArray(denoise_function(maskedInput, kw));
        for (let i = 0; i < total; ++i) {
          if (Number((maskArr.data as any)[i]) !== 0) {
            (out.data as any)[i] = Number((denoised.data as any)[i]);
          }
        }
      }
      return out;
    }

    const phaseRanges = Array.from({ length: spatialRank }, () =>
      Array.from({ length: stride }, (_, k) => k),
    );
    const phases = cartesianProduct(phaseRanges);
    for (const offsets of phases) {
      const maskedInput = img.copy();
      for (let i = 0; i < total; ++i) {
        let rem = i;
        let match = true;
        for (let d = 0; d < spatialRank; ++d) {
          const c = Math.floor(rem / strides[d]);
          rem -= c * strides[d];
          if ((c % stride) !== offsets[d]) {
            match = false;
            break;
          }
        }
        if (match) {
          (maskedInput.data as any)[i] = Number((interp.data as any)[i]);
        }
      }
      const denoised = asNDArray(denoise_function(maskedInput, kw));
      for (let i = 0; i < total; ++i) {
        let rem = i;
        let match = true;
        for (let d = 0; d < spatialRank; ++d) {
          const c = Math.floor(rem / strides[d]);
          rem -= c * strides[d];
          if ((c % stride) !== offsets[d]) {
            match = false;
            break;
          }
        }
        if (match) {
          (out.data as any)[i] = Number((denoised.data as any)[i]);
        }
      }
    }
    return out;
  }

  function calibrate_denoiser(
    image: ArrayLikeInput,
    denoise_function: (img: NDArray, kw?: Record<string, any>) => ArrayLikeInput,
    denoise_parameters: Record<string, any[]>,
    options: CalibrateDenoiserOptions = {},
  ): ((img: ArrayLikeInput) => NDArray) | [((img: ArrayLikeInput) => NDArray), [Record<string, any>[], number[]]] {
    const {
      stride = 4,
      approximate_loss = true,
      extra_output = false,
    } = options;
    const img = imgAsFloat(asNDArray(image));
    const keys = Object.keys(denoise_parameters);
    const valueLists = keys.map((k) => denoise_parameters[k]);
    const paramCombos = cartesianProduct(valueLists).map((vals) => {
      const obj: Record<string, any> = {};
      keys.forEach((k, idx) => { obj[k] = vals[idx]; });
      return obj;
    });

    const losses: number[] = [];
    for (const kw of paramCombos) {
      const spatialRank = img.ndim - (kw.channel_axis !== null && kw.channel_axis !== undefined ? 1 : 0);
      let denoised: NDArray;
      let mse = 0.0;
      if (approximate_loss) {
        const phase = Math.floor(Math.pow(stride, spatialRank) / 2);
        const offsets = new Array<number>(spatialRank).fill(0);
        let tmp = phase;
        for (let d = spatialRank - 1; d >= 0; --d) {
          offsets[d] = tmp % stride;
          tmp = Math.floor(tmp / stride);
        }
        const maskBuf = new Uint8Array(img.size);
        for (let i = 0; i < img.size; ++i) {
          let rem = i;
          let match = true;
          for (let d = 0; d < spatialRank; ++d) {
            const c = Math.floor(rem / img.strides[d]);
            rem -= c * img.strides[d];
            if ((c % stride) !== offsets[d]) {
              match = false;
              break;
            }
          }
          if (match) maskBuf[i] = 1;
        }
        const maskArr = new NDArray(maskBuf, img.shape, 'bool');
        denoised = denoise_invariant(img, denoise_function, {
          stride,
          masks: [maskArr],
          denoiser_kwargs: kw,
        });
        let count = 0;
        for (let i = 0; i < img.size; ++i) {
          if (maskBuf[i]) {
            const diff = Number((img.data as any)[i]) - Number((denoised.data as any)[i]);
            mse += diff * diff;
            count++;
          }
        }
        mse /= Math.max(1, count);
      } else {
        denoised = denoise_invariant(img, denoise_function, {
          stride,
          denoiser_kwargs: kw,
        });
        for (let i = 0; i < img.size; ++i) {
          const diff = Number((img.data as any)[i]) - Number((denoised.data as any)[i]);
          mse += diff * diff;
        }
        mse /= Math.max(1, img.size);
      }
      losses.push(mse);
    }

    let bestIdx = 0;
    for (let i = 1; i < losses.length; ++i) {
      if (losses[i] < losses[bestIdx]) bestIdx = i;
    }
    const bestParams = paramCombos[bestIdx];
    const calibrated = (targetImage: ArrayLikeInput): NDArray =>
      denoise_invariant(targetImage, denoise_function, {
        stride,
        denoiser_kwargs: bestParams,
      });

    if (extra_output) {
      return [calibrated, [paramCombos, losses]];
    }
    return calibrated;
  }

  return {
    ball_kernel,
    calibrate_denoiser,
    cycle_spin,
    denoise_bilateral,
    denoise_invariant,
    denoise_nl_means,
    denoise_tv_bregman,
    denoise_tv_chambolle,
    denoise_wavelet,
    ellipsoid_kernel,
    estimate_sigma,
    inpaint_biharmonic,
    richardson_lucy,
    rolling_ball,
    unsupervised_wiener,
    unwrap_phase,
    wiener,
  };
}
