import {
  HeapNDArray,
  NDArray,
  NDArrayInput,
  allocTypedArray,
  asNDArray,
  readOutputArray,
  toVecDouble,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
} from '../ndarray.js';
import { isOptionsObject } from '../helpers.js';
import { AnyTypedArray, DTypeName, SlimCVWasmModule } from '../types.js';

export type ArrayLikeInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export interface RollingBallOptions {
  radius?: number;
  kernel?: ArrayLikeInput | null;
  nansafe?: boolean;
  workers?: number | null;
}

export interface RollingBallParabolicOptions {
  radius?: number;
  sampling?: number | number[] | null;
  light_background?: boolean;
}

export interface RollingBallFastOptions {
  radius?: number;
  shrink_factor?: number | null;
  light_background?: boolean;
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

export type PoissonBlendMethod = 'normal' | 'mixed' | 'monochrome';

export interface PoissonBlendOptions {
  center?: readonly [number, number] | readonly number[] | null;
  method?: PoissonBlendMethod;
}

export interface InpaintTeleaOptions {
  radius?: number;
}

export interface CalibrateDebevecOptions {
  lam?: number;
  samples?: number;
}

export interface MergeDebevecOptions {
  response?: ArrayLikeInput | null;
}

export interface MergeMertensOptions {
  contrast_weight?: number;
  saturation_weight?: number;
  exposure_weight?: number;
}

export interface TonemapReinhardOptions {
  gamma?: number;
  intensity?: number;
  light_adapt?: number;
  color_adapt?: number;
}

export interface TonemapDragoOptions {
  gamma?: number;
  saturation?: number;
  bias?: number;
}

export interface TonemapDurandOptions {
  gamma?: number;
  contrast?: number;
  saturation?: number;
  sigma_spatial?: number;
  sigma_range?: number;
}

export interface TonemapMantiukOptions {
  gamma?: number;
  scale?: number;
  saturation?: number;
}

export interface DehazeDcpOptions {
  patch_size?: number;
  omega?: number;
  t_min?: number;
  radius?: number;
  eps?: number;
}

export interface MultibandBlendOptions {
  levels?: number;
}

export interface RichardsonLucy3DOptions {
  num_iter?: number;
  accelerated?: boolean;
  reflective_bc?: boolean;
  clip?: boolean;
  eps?: number;
}

export interface DeconvolveTvAdmmOptions {
  lam?: number;
  rho?: number;
  max_iters?: number;
  tol?: number;
  isotropic?: boolean;
}

export interface InpaintPatchMatchOptions {
  patch_size?: number;
  num_iters?: number;
  pyramid_levels?: number;
  seed?: number;
}

export interface DenoiseBm3dOptions {
  stage?: 'all' | 'hard';
  patch_size?: number;
  search_window?: number;
  max_matches?: number;
  step?: number;
}

export interface SuperresBtvOptions {
  scale?: number;
  shifts?: NDArrayInput | null;
  psf_sigma?: number;
  lam?: number;
  alpha?: number;
  p_radius?: number;
  max_iters?: number;
}

export interface FocusStackOptions {
  kernel_size?: number;
  levels?: number;
}

export interface MergeBurstHdrPlusOptions {
  tile_size?: number;
  noise_sigma?: number;
  c_factor?: number;
}

export interface AlphaMattingClosedFormOptions {
  eps?: number;
  win_radius?: number;
}

type WasmExt = SlimCVWasmModule & {
  restoration_focus_stack(
    imgsPtr: number,
    imgsDt: number,
    imgsSh: any,
    kernelSize: number,
    levels: number,
  ): any;
  restoration_merge_burst_hdr_plus(
    framesPtr: number,
    framesDt: number,
    framesSh: any,
    tileSize: number,
    noiseSigma: number,
    cFactor: number,
  ): any;
  restoration_alpha_matting_closed_form(
    imgPtr: number,
    imgDt: number,
    imgSh: any,
    triPtr: number,
    triDt: number,
    triSh: any,
    eps: number,
    winRadius: number,
  ): any;
};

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
  const ext = mod as WasmExt;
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

  function rolling_ball_parabolic(image: ArrayLikeInput, options: RollingBallParabolicOptions = {}): NDArray {
    const {
      radius = 100,
      sampling = null,
      light_background = false,
    } = options;
    const arr = asNDArray(image);
    const sampList = sampling === null || sampling === undefined
      ? []
      : (typeof sampling === 'number' ? new Array<number>(arr.ndim).fill(sampling) : sampling);
    const sampVec = toVecDouble(mod, sampList);
    try {
      return withInputBuffer(mod, arr, (iPtr, iDt, iShape) =>
        readOutputArray(
          mod,
          mod.restoration_rolling_ball_parabolic(iPtr, iDt, iShape, radius, sampVec, light_background),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      sampVec.delete();
    }
  }

  function rolling_ball_fast(image: ArrayLikeInput, options: RollingBallFastOptions = {}): NDArray {
    const {
      radius = 100,
      shrink_factor = null,
      light_background = false,
      nansafe = false,
      workers = null,
    } = options;
    const shrink = shrink_factor === null || shrink_factor === undefined ? 0 : shrink_factor;
    const w = workers === null || workers === undefined ? 0 : workers;
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iShape) =>
        readOutputArray(
          mod,
          mod.restoration_rolling_ball_fast(
            iPtr, iDt, iShape, radius, shrink, light_background, nansafe, w,
          ),
        ),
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
    if (wavelet !== 'haar' && wavelet !== 'db1' && wavelet !== 'db2') {
      throw new Error(`Unsupported wavelet '${wavelet}'; expected 'haar', 'db1', or 'db2'`);
    }
    if (mode !== 'soft' && mode !== 'hard') {
      throw new Error(`Unsupported wavelet threshold mode '${mode}'`);
    }
    if (method !== 'BayesShrink' && method !== 'VisuShrink') {
      throw new Error(`Unsupported wavelet threshold method '${method}'`);
    }

    return withChannelAxis(asNDArray(image), channel_axis, (arr, multichannel) => {
      if (convert2ycbcr && (!multichannel || arr.shape[arr.ndim - 1] !== 3)) {
        throw new Error('convert2ycbcr requires a channel axis of size 3');
      }
      const spatialRank = arr.ndim - (multichannel ? 1 : 0);
      const filterLength = wavelet === 'db2' ? 4 : 2;
      const minDim = Math.min(...arr.shape.slice(0, spatialRank));
      const maxLevel = Math.max(0, Math.floor(Math.log2(Math.max(1, Math.floor(minDim / (filterLength - 1))))));
      const levels = wavelet_levels ?? Math.max(maxLevel - 3, 1);
      if (levels === 0) {
        const normalized = imgAsFloat(arr);
        return normalized === arr ? arr.copy() : normalized;
      }
      return withInputBuffer(mod, arr, (ptr, dt, shape) =>
        readOutputArray(
          mod,
          mod.restoration_denoise_wavelet(
            ptr, dt, shape,
            spatialRank, filterLength, levels,
            sigma ?? 0.0, sigma === null,
            mode === 'soft', method === 'BayesShrink', convert2ycbcr, rescale_sigma,
          ),
        ),
      );
    });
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

  function stackExposureImages(images: ArrayLikeInput | ArrayLikeInput[], apiName: string): NDArray {
    if (!Array.isArray(images)) {
      const arr = asNDArray(images);
      if (arr.ndim !== 3 && arr.ndim !== 4) {
        throw new Error(`${apiName} array input must be 3D (P, H, W) or 4D (P, H, W, C)`);
      }
      return arr;
    }
    if (images.length === 0) {
      throw new Error(`${apiName} requires a non-empty sequence of images`);
    }
    const items = images.map((img) => asNDArray(img));
    const first = items[0];
    if (first.ndim !== 2 && first.ndim !== 3) {
      if (items.every((item) => item.ndim === 1 || item.ndim === 2)) {
        // Nested JS 3D/4D array like [[[...]]]
        const stacked = asNDArray(images);
        if (stacked.ndim === 3 || stacked.ndim === 4) {
          return stacked;
        }
      }
      throw new Error(`${apiName} images must be 2D (H, W) or 3D (H, W, C)`);
    }
    const shape0 = first.shape;
    let commonDtype: DTypeName | null = first.dtype;
    for (let i = 1; i < items.length; ++i) {
      const item = items[i];
      if (item.ndim !== shape0.length || item.shape.some((d, idx) => d !== shape0[idx])) {
        throw new Error(`${apiName} requires all exposure images to have identical shapes`);
      }
      if (item.dtype !== commonDtype) {
        commonDtype = null;
      }
    }
    const targetDtype: DTypeName = commonDtype ?? 'float64';
    const sliceLen = first.size;
    const outBuf = allocTypedArray(targetDtype, items.length * sliceLen);
    for (let i = 0; i < items.length; ++i) {
      const prepared = commonDtype !== null
        ? items[i]
        : (items[i].dtype === 'float32' || items[i].dtype === 'float64' ? items[i].astype('float64') : imgAsFloat(items[i]));
      (outBuf as any).set(prepared.data as any, i * sliceLen);
    }
    return new NDArray(outBuf, [items.length, ...shape0], targetDtype);
  }

  function toFlatNumberList(vals: ArrayLikeInput): number[] {
    const arr = asNDArray(vals);
    const out = new Array<number>(arr.size);
    const data = arr.data as any;
    for (let i = 0; i < arr.size; ++i) {
      out[i] = Number(data[i]);
    }
    return out;
  }

  function poisson_blend(
    src: ArrayLikeInput,
    dst: ArrayLikeInput,
    mask: ArrayLikeInput,
    centerOrOpts: readonly number[] | null | PoissonBlendOptions = null,
    methodArg: PoissonBlendMethod = 'normal',
  ): NDArray {
    let center: readonly number[] | null = null;
    let method: PoissonBlendMethod = methodArg;
    if (isOptionsObject(centerOrOpts)) {
      const opts = centerOrOpts as PoissonBlendOptions;
      center = opts.center ?? null;
      method = opts.method ?? methodArg;
    } else {
      center = centerOrOpts ?? null;
    }

    let srcArr = asNDArray(src);
    const dstArr = asNDArray(dst);
    if (srcArr.ndim !== 2 && srcArr.ndim !== 3) {
      throw new Error('poisson_blend src must be 2D (H, W) or 3D (H, W, C)');
    }
    if (dstArr.ndim !== 2 && dstArr.ndim !== 3) {
      throw new Error('poisson_blend dst must be 2D (H, W) or 3D (H, W, C)');
    }
    const sh = srcArr.shape[0];
    const sw = srcArr.shape[1];
    const sc = srcArr.ndim === 3 ? srcArr.shape[2] : 1;
    const dh = dstArr.shape[0];
    const dw = dstArr.shape[1];
    const dc = dstArr.ndim === 3 ? dstArr.shape[2] : 1;

    if (sc !== dc) {
      if (sc === 1 && dc > 1) {
        const outBuf = allocTypedArray(srcArr.dtype, sh * sw * dc);
        const sData = srcArr.data as any;
        const dData = outBuf as any;
        for (let i = 0; i < sh * sw; ++i) {
          const val = sData[i];
          for (let c = 0; c < dc; ++c) dData[i * dc + c] = val;
        }
        srcArr = new NDArray(outBuf, [sh, sw, dc], srcArr.dtype);
      } else if (dc === 1 && sc >= 3 && method === 'monochrome') {
        const lum = new Float64Array(sh * sw);
        const sData = srcArr.data as any;
        for (let i = 0; i < sh * sw; ++i) {
          lum[i] = 0.299 * Number(sData[i * sc]) + 0.587 * Number(sData[i * sc + 1]) + 0.114 * Number(sData[i * sc + 2]);
        }
        srcArr = new NDArray(lum, dstArr.ndim === 3 ? [sh, sw, 1] : [sh, sw], 'float64');
      } else {
        throw new Error('src and dst channel counts are incompatible');
      }
    }

    let centerY = Math.floor(dh / 2);
    let centerX = Math.floor(dw / 2);
    if (center !== null && center !== undefined) {
      if (center.length !== 2) {
        throw new Error('center must have length 2 (row, col)');
      }
      centerY = Number(center[0]);
      centerX = Number(center[1]);
    }

    try {
      return withInputBuffer(mod, srcArr, (sPtr, sDt, sSh) =>
        withInputBuffer(mod, dstArr, (dPtr, dDt, dSh) =>
          withInputBuffer(mod, mask, (mPtr, mDt, mSh) =>
            readOutputArray(
              mod,
              mod.restoration_poisson_blend(
                sPtr, sDt, sSh,
                dPtr, dDt, dSh,
                mPtr, mDt, mSh,
                centerY, centerX, method,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function inpaint_telea(
    image: ArrayLikeInput,
    mask: ArrayLikeInput,
    radiusOrOpts: number | InpaintTeleaOptions = 3.0,
  ): NDArray {
    const radius = isOptionsObject(radiusOrOpts) ? (radiusOrOpts.radius ?? 3.0) : radiusOrOpts;
    if (!Number.isFinite(radius) || radius <= 0) {
      throw new Error('radius must be finite and > 0');
    }
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iSh) =>
        withInputBuffer(mod, mask, (mPtr, mDt, mSh) =>
          readOutputArray(mod, mod.restoration_inpaint_telea(iPtr, iDt, iSh, mPtr, mDt, mSh, radius)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function calibrate_debevec(
    images: ArrayLikeInput | ArrayLikeInput[],
    times: ArrayLikeInput,
    lamOrOpts: number | CalibrateDebevecOptions = 10.0,
    samplesArg = 70,
  ): NDArray {
    const lam = isOptionsObject(lamOrOpts) ? (lamOrOpts.lam ?? 10.0) : lamOrOpts;
    const samples = isOptionsObject(lamOrOpts) ? (lamOrOpts.samples ?? samplesArg) : samplesArg;
    const stacked = stackExposureImages(images, 'calibrate_debevec');
    const timesVec = toVecDouble(mod, toFlatNumberList(times));
    try {
      return withInputBuffer(mod, stacked, (iPtr, iDt, iSh) =>
        readOutputArray(mod, mod.restoration_calibrate_debevec(iPtr, iDt, iSh, timesVec, lam, samples)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      timesVec.delete();
    }
  }

  function merge_debevec(
    images: ArrayLikeInput | ArrayLikeInput[],
    times: ArrayLikeInput,
    responseOrOpts: ArrayLikeInput | null | MergeDebevecOptions = null,
  ): NDArray {
    const response = isOptionsObject(responseOrOpts)
      ? ((responseOrOpts as MergeDebevecOptions).response ?? null)
      : responseOrOpts;
    const stacked = stackExposureImages(images, 'merge_debevec');
    const timesVec = toVecDouble(mod, toFlatNumberList(times));
    try {
      return withInputBuffer(mod, stacked, (iPtr, iDt, iSh) =>
        withOptionalInputBuffer(mod, response, (rPtr, rDt, rSh) =>
          readOutputArray(
            mod,
            mod.restoration_merge_debevec(iPtr, iDt, iSh, timesVec, rPtr, rDt, rSh),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      timesVec.delete();
    }
  }

  function merge_mertens(
    images: ArrayLikeInput | ArrayLikeInput[],
    contrastOrOpts: number | MergeMertensOptions = 1.0,
    saturationArg = 1.0,
    exposureArg = 0.0,
  ): NDArray {
    let contrast_weight = 1.0;
    let saturation_weight = saturationArg;
    let exposure_weight = exposureArg;
    if (isOptionsObject(contrastOrOpts)) {
      contrast_weight = contrastOrOpts.contrast_weight ?? 1.0;
      saturation_weight = contrastOrOpts.saturation_weight ?? saturationArg;
      exposure_weight = contrastOrOpts.exposure_weight ?? exposureArg;
    } else {
      contrast_weight = contrastOrOpts;
    }
    const stacked = stackExposureImages(images, 'merge_mertens');
    try {
      return withInputBuffer(mod, stacked, (iPtr, iDt, iSh) =>
        readOutputArray(
          mod,
          mod.restoration_merge_mertens(iPtr, iDt, iSh, contrast_weight, saturation_weight, exposure_weight),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function tonemap_reinhard(
    hdr: ArrayLikeInput,
    gammaOrOpts: number | TonemapReinhardOptions = 1.0,
    intensityArg = 0.0,
    lightAdaptArg = 1.0,
    colorAdaptArg = 0.0,
  ): NDArray {
    let gamma = 1.0;
    let intensity = intensityArg;
    let light_adapt = lightAdaptArg;
    let color_adapt = colorAdaptArg;
    if (isOptionsObject(gammaOrOpts)) {
      gamma = gammaOrOpts.gamma ?? 1.0;
      intensity = gammaOrOpts.intensity ?? intensityArg;
      light_adapt = gammaOrOpts.light_adapt ?? lightAdaptArg;
      color_adapt = gammaOrOpts.color_adapt ?? colorAdaptArg;
    } else {
      gamma = gammaOrOpts;
    }
    try {
      return withInputBuffer(mod, hdr, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.restoration_tonemap_reinhard(ptr, dt, sh, gamma, intensity, light_adapt, color_adapt),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function tonemap_drago(
    hdr: ArrayLikeInput,
    gammaOrOpts: number | TonemapDragoOptions = 1.0,
    saturationArg = 1.0,
    biasArg = 0.85,
  ): NDArray {
    let gamma = 1.0;
    let saturation = saturationArg;
    let bias = biasArg;
    if (isOptionsObject(gammaOrOpts)) {
      gamma = gammaOrOpts.gamma ?? 1.0;
      saturation = gammaOrOpts.saturation ?? saturationArg;
      bias = gammaOrOpts.bias ?? biasArg;
    } else {
      gamma = gammaOrOpts;
    }
    try {
      return withInputBuffer(mod, hdr, (ptr, dt, sh) =>
        readOutputArray(mod, mod.restoration_tonemap_drago(ptr, dt, sh, gamma, saturation, bias)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function tonemap_durand(
    hdr: ArrayLikeInput,
    gammaOrOpts: number | TonemapDurandOptions = 1.0,
    contrastArg = 4.0,
    saturationArg = 1.0,
    sigmaSpatialArg = 8.0,
    sigmaRangeArg = 0.4,
  ): NDArray {
    let gamma = 1.0;
    let contrast = contrastArg;
    let saturation = saturationArg;
    let sigma_spatial = sigmaSpatialArg;
    let sigma_range = sigmaRangeArg;
    if (isOptionsObject(gammaOrOpts)) {
      gamma = gammaOrOpts.gamma ?? 1.0;
      contrast = gammaOrOpts.contrast ?? contrastArg;
      saturation = gammaOrOpts.saturation ?? saturationArg;
      sigma_spatial = gammaOrOpts.sigma_spatial ?? sigmaSpatialArg;
      sigma_range = gammaOrOpts.sigma_range ?? sigmaRangeArg;
    } else {
      gamma = gammaOrOpts;
    }
    try {
      return withInputBuffer(mod, hdr, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.restoration_tonemap_durand(ptr, dt, sh, gamma, contrast, saturation, sigma_spatial, sigma_range),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function tonemap_mantiuk(
    hdr: ArrayLikeInput,
    gammaOrOpts: number | TonemapMantiukOptions = 1.0,
    scaleArg = 0.7,
    saturationArg = 1.0,
  ): NDArray {
    let gamma = 1.0;
    let scale = scaleArg;
    let saturation = saturationArg;
    if (isOptionsObject(gammaOrOpts)) {
      gamma = gammaOrOpts.gamma ?? 1.0;
      scale = gammaOrOpts.scale ?? scaleArg;
      saturation = gammaOrOpts.saturation ?? saturationArg;
    } else {
      gamma = gammaOrOpts;
    }
    try {
      return withInputBuffer(mod, hdr, (ptr, dt, sh) =>
        readOutputArray(mod, mod.restoration_tonemap_mantiuk(ptr, dt, sh, gamma, scale, saturation)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function dehaze_dcp(
    image: ArrayLikeInput,
    patchSizeOrOpts: number | DehazeDcpOptions = 15,
    omegaArg = 0.95,
    tMinArg = 0.1,
    radiusArg = 40,
    epsArg = 1e-3,
  ): NDArray {
    let patch_size = 15;
    let omega = omegaArg;
    let t_min = tMinArg;
    let radius = radiusArg;
    let eps = epsArg;
    if (isOptionsObject(patchSizeOrOpts)) {
      patch_size = patchSizeOrOpts.patch_size ?? 15;
      omega = patchSizeOrOpts.omega ?? omegaArg;
      t_min = patchSizeOrOpts.t_min ?? tMinArg;
      radius = patchSizeOrOpts.radius ?? radiusArg;
      eps = patchSizeOrOpts.eps ?? epsArg;
    } else {
      patch_size = patchSizeOrOpts;
    }
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.restoration_dehaze_dcp(ptr, dt, sh, patch_size | 0, omega, t_min, radius | 0, eps),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function multiband_blend(
    img1: ArrayLikeInput,
    img2: ArrayLikeInput,
    mask: ArrayLikeInput,
    levelsOrOpts: number | MultibandBlendOptions = 5,
  ): NDArray {
    const levels = isOptionsObject(levelsOrOpts) ? (levelsOrOpts.levels ?? 5) : levelsOrOpts;
    try {
      return withInputBuffer(mod, img1, (p1, dt1, sh1) =>
        withInputBuffer(mod, img2, (p2, dt2, sh2) =>
          withInputBuffer(mod, mask, (mp, mdt, msh) =>
            readOutputArray(mod, mod.restoration_multiband_blend(p1, dt1, sh1, p2, dt2, sh2, mp, mdt, msh, levels | 0)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function richardson_lucy_3d(
    image: ArrayLikeInput,
    psf: ArrayLikeInput,
    options: RichardsonLucy3DOptions = {},
  ): NDArray {
    const {
      num_iter = 30,
      accelerated = true,
      reflective_bc = true,
      clip = true,
      eps = 1e-12,
    } = options;
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iShape) =>
        withInputBuffer(mod, psf, (pPtr, pDt, pShape) =>
          readOutputArray(
            mod,
            mod.restoration_richardson_lucy_3d(
              iPtr, iDt, iShape,
              pPtr, pDt, pShape,
              Math.trunc(num_iter), Boolean(accelerated), Boolean(reflective_bc), Boolean(clip), Number(eps),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function deconvolve_tv_admm(
    image: ArrayLikeInput,
    psf: ArrayLikeInput,
    options: DeconvolveTvAdmmOptions = {},
  ): NDArray {
    const {
      lam = 0.01,
      rho = 1.0,
      max_iters = 100,
      tol = 1e-4,
      isotropic = true,
    } = options;
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iShape) =>
        withInputBuffer(mod, psf, (pPtr, pDt, pShape) =>
          readOutputArray(
            mod,
            mod.restoration_deconvolve_tv_admm(
              iPtr, iDt, iShape,
              pPtr, pDt, pShape,
              Number(lam), Number(rho), Math.trunc(max_iters), Number(tol), Boolean(isotropic),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function inpaint_patchmatch(
    image: ArrayLikeInput,
    mask: ArrayLikeInput,
    options: InpaintPatchMatchOptions = {},
  ): NDArray {
    const {
      patch_size = 7,
      num_iters = 5,
      pyramid_levels = 3,
      seed = 42,
    } = options;
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iShape) =>
        withInputBuffer(mod, mask, (mPtr, mDt, mShape) =>
          readOutputArray(
            mod,
            mod.restoration_inpaint_patchmatch(
              iPtr, iDt, iShape,
              mPtr, mDt, mShape,
              Math.trunc(patch_size), Math.trunc(num_iters), Math.trunc(pyramid_levels), Number(seed),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function denoise_bm3d(
    image: ArrayLikeInput,
    sigma: number,
    options: DenoiseBm3dOptions = {},
  ): NDArray {
    const {
      stage = 'all',
      patch_size = 8,
      search_window = 25,
      max_matches = 16,
      step = 3,
    } = options;
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iShape) =>
        readOutputArray(
          mod,
          mod.restoration_denoise_bm3d(
            iPtr, iDt, iShape,
            Number(sigma), stage, Math.trunc(patch_size), Math.trunc(search_window), Math.trunc(max_matches), Math.trunc(step),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function stackImageFrames(frames: NDArrayInput | readonly NDArrayInput[], fnName: string): NDArray | HeapNDArray {
    if (!Array.isArray(frames)) {
      const single = frames as NDArrayInput;
      const arr = single instanceof HeapNDArray ? single : asNDArray(single);
      if (arr.ndim !== 3 && arr.ndim !== 4) {
        throw new Error(`${fnName} frames array input must be 3D (N, H, W) or 4D (N, H, W, C)`);
      }
      return arr;
    }
    if (frames.length === 0) {
      throw new Error(`${fnName} requires a non-empty sequence of frames`);
    }
    const items = frames.map((f) => asNDArray(f));
    const first = items[0];
    if (first.ndim !== 2 && first.ndim !== 3) {
      if (items.every((item) => item.ndim === 1 || item.ndim === 2)) {
        const stacked = asNDArray(frames as any[]);
        if (stacked.ndim === 3 || stacked.ndim === 4) {
          return stacked;
        }
      }
      throw new Error(`${fnName} frames must be 2D (H, W) or 3D (H, W, C)`);
    }
    const shape0 = first.shape;
    let commonDtype: DTypeName | null = first.dtype;
    for (let i = 1; i < items.length; ++i) {
      const item = items[i];
      if (item.ndim !== shape0.length || item.shape.some((d, idx) => d !== shape0[idx])) {
        throw new Error(`${fnName} requires all frames to have identical shapes`);
      }
      if (item.dtype !== commonDtype) {
        commonDtype = null;
      }
    }
    const targetDtype: DTypeName = commonDtype ?? 'float64';
    const sliceLen = first.size;
    const outBuf = allocTypedArray(targetDtype, items.length * sliceLen);
    for (let i = 0; i < items.length; ++i) {
      const prepared = items[i].dtype === targetDtype ? items[i] : items[i].astype(targetDtype);
      (outBuf as any).set(prepared.data as any, i * sliceLen);
    }
    return new NDArray(outBuf, [items.length, ...shape0], targetDtype);
  }

  function superres_btv(
    frames: NDArrayInput | readonly NDArrayInput[],
    scaleOrOpts: number | SuperresBtvOptions = 2,
    options: Omit<SuperresBtvOptions, 'scale'> = {},
  ): NDArray {
    let scale = 2;
    let opts: Omit<SuperresBtvOptions, 'scale'> = options;
    if (isOptionsObject(scaleOrOpts)) {
      scale = scaleOrOpts.scale ?? 2;
      opts = scaleOrOpts;
    } else {
      scale = scaleOrOpts;
    }
    const {
      shifts = null,
      psf_sigma = 0.8,
      lam = 0.05,
      alpha = 0.6,
      p_radius = 2,
      max_iters = 40,
    } = opts;
    const stacked = stackImageFrames(frames, 'superres_btv');
    try {
      return withInputBuffer(mod, stacked, (fPtr, fDt, fShape) =>
        withOptionalInputBuffer(mod, shifts, (sPtr, sDt, sShape) =>
          readOutputArray(
            mod,
            mod.restoration_superres_btv(
              fPtr, fDt, fShape,
              Math.trunc(scale),
              sPtr, sDt, sShape,
              Number(psf_sigma), Number(lam), Number(alpha), Math.trunc(p_radius), Math.trunc(max_iters),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function focus_stack(
    images: NDArrayInput | readonly NDArrayInput[],
    kernelSizeOrOpts: number | FocusStackOptions = 5,
    levels = 4,
  ): NDArray {
    let kernelSizeVal = 5;
    let levelsVal = levels;
    if (isOptionsObject(kernelSizeOrOpts)) {
      kernelSizeVal = kernelSizeOrOpts.kernel_size ?? 5;
      levelsVal = kernelSizeOrOpts.levels ?? levels;
    } else {
      kernelSizeVal = kernelSizeOrOpts;
    }
    const stacked = stackImageFrames(images, 'focus_stack');
    try {
      return withInputBuffer(mod, stacked, (iPtr, iDt, iShape) =>
        readOutputArray(
          mod,
          ext.restoration_focus_stack(
            iPtr,
            iDt,
            iShape,
            Math.trunc(kernelSizeVal),
            Math.trunc(levelsVal),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function merge_burst_hdr_plus(
    frames: NDArrayInput | readonly NDArrayInput[],
    tileSizeOrOpts: number | MergeBurstHdrPlusOptions = 16,
    noise_sigma = 0.02,
    c_factor = 8.0,
  ): NDArray {
    let tileSizeVal = 16;
    let noiseSigmaVal = noise_sigma;
    let cFactorVal = c_factor;
    if (isOptionsObject(tileSizeOrOpts)) {
      tileSizeVal = tileSizeOrOpts.tile_size ?? 16;
      noiseSigmaVal = tileSizeOrOpts.noise_sigma ?? noise_sigma;
      cFactorVal = tileSizeOrOpts.c_factor ?? c_factor;
    } else {
      tileSizeVal = tileSizeOrOpts;
    }
    const stacked = stackImageFrames(frames, 'merge_burst_hdr_plus');
    try {
      return withInputBuffer(mod, stacked, (fPtr, fDt, fShape) =>
        readOutputArray(
          mod,
          ext.restoration_merge_burst_hdr_plus(
            fPtr,
            fDt,
            fShape,
            Math.trunc(tileSizeVal),
            Number(noiseSigmaVal),
            Number(cFactorVal),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function alpha_matting_closed_form(
    image: NDArrayInput,
    trimap: NDArrayInput,
    epsOrOpts: number | AlphaMattingClosedFormOptions = 1e-7,
    win_radius = 1,
  ): NDArray {
    let epsVal = 1e-7;
    let winRadiusVal = win_radius;
    if (isOptionsObject(epsOrOpts)) {
      epsVal = epsOrOpts.eps ?? 1e-7;
      winRadiusVal = epsOrOpts.win_radius ?? win_radius;
    } else {
      epsVal = epsOrOpts;
    }
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iShape) =>
        withInputBuffer(mod, trimap, (tPtr, tDt, tShape) =>
          readOutputArray(
            mod,
            ext.restoration_alpha_matting_closed_form(
              iPtr,
              iDt,
              iShape,
              tPtr,
              tDt,
              tShape,
              Number(epsVal),
              Math.trunc(winRadiusVal),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    alpha_matting_closed_form,
    ball_kernel,
    calibrate_debevec,
    calibrate_denoiser,
    cycle_spin,
    deconvolve_tv_admm,
    dehaze_dcp,
    denoise_bilateral,
    denoise_bm3d,
    denoise_invariant,
    denoise_nl_means,
    denoise_tv_bregman,
    denoise_tv_chambolle,
    denoise_wavelet,
    ellipsoid_kernel,
    estimate_sigma,
    focus_stack,
    inpaint_biharmonic,
    inpaint_patchmatch,
    inpaint_telea,
    merge_burst_hdr_plus,
    merge_debevec,
    merge_mertens,
    multiband_blend,
    poisson_blend,
    richardson_lucy,
    richardson_lucy_3d,
    rolling_ball,
    rolling_ball_fast,
    rolling_ball_parabolic,
    superres_btv,
    tonemap_drago,
    tonemap_durand,
    tonemap_mantiuk,
    tonemap_reinhard,
    unsupervised_wiener,
    unwrap_phase,
    wiener,
  };
}
