import { isOptionsObject, resolveChannelAxis } from '../helpers.js';
import {
  NDArray,
  allocTypedArray,
  asNDArray,
  callRawArrayOp,
  readOutputArray,
  readOutputArrayList,
  toVecDouble,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
  withWasmInput,
} from '../ndarray.js';
import { AnyTypedArray, DTypeName, SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];
export type RangeSpec = 'image' | 'dtype' | readonly [number, number];

function dtypeRange(dt: DTypeName): [number, number] {
  switch (dt) {
    case 'bool': return [0, 1];
    case 'uint8': return [0, 255];
    case 'int8': return [-128, 127];
    case 'uint16': return [0, 65535];
    case 'int16': return [-32768, 32767];
    case 'uint32': return [0, 4294967295];
    case 'int32': return [-2147483648, 2147483647];
    case 'uint64': return [0, 18446744073709551615];
    case 'int64': return [-9223372036854775808, 9223372036854775807];
    case 'float32':
    case 'float64': return [-1, 1];
    default:
      throw new Error(`Unsupported dtype: ${dt}`);
  }
}

export function createExposureModule(mod: SlimCVWasmModule) {
  function adjust_gamma(
    image: ArrayInput,
    gammaOrOpts: number | { gamma?: number; gain?: number } = 1,
    gain = 1,
  ): NDArray {
    let g = 1, k = 1;
    if (typeof gammaOrOpts === 'object' && gammaOrOpts !== null) {
      g = gammaOrOpts.gamma ?? 1;
      k = gammaOrOpts.gain ?? 1;
    } else {
      g = gammaOrOpts;
      k = gain;
    }
    const rawAdjustGamma = mod._slimcv_adjust_gamma_f64_raw;
    if (typeof rawAdjustGamma === 'function') {
      const arr = asNDArray(image);
      if (arr.dtype === 'float64' && Number.isFinite(g) && Number.isFinite(k) && g >= 0 && k >= 0) {
        const res = callRawArrayOp(mod, arr, 'float64', arr.shape, null, (inPtr, _inDt, outPtr) =>
          rawAdjustGamma.call(mod, inPtr, arr.size, g, k, outPtr),
        );
        if (res !== null) return res;
      }
    }
    return withWasmInput(mod, image, (ptr, dt, sh) =>
      readOutputArray(mod, mod.exposure_adjust(ptr, dt, sh, 0, g, k, false)),
    );
  }

  function adjust_log(
    image: ArrayInput,
    gainOrOpts: number | { gain?: number; inv?: boolean } = 1,
    inv = false,
  ): NDArray {
    let k = 1, inverse = false;
    if (typeof gainOrOpts === 'object' && gainOrOpts !== null) {
      k = gainOrOpts.gain ?? 1;
      inverse = gainOrOpts.inv ?? false;
    } else {
      k = gainOrOpts;
      inverse = inv;
    }
    return withWasmInput(mod, image, (ptr, dt, sh) =>
      readOutputArray(mod, mod.exposure_adjust(ptr, dt, sh, 1, 0, k, inverse)),
    );
  }

  function adjust_sigmoid(
    image: ArrayInput,
    cutoffOrOpts: number | { cutoff?: number; gain?: number; inv?: boolean } = 0.5,
    gain = 10,
    inv = false,
  ): NDArray {
    let c = 0.5, k = 10, inverse = false;
    if (typeof cutoffOrOpts === 'object' && cutoffOrOpts !== null) {
      c = cutoffOrOpts.cutoff ?? 0.5;
      k = cutoffOrOpts.gain ?? 10;
      inverse = cutoffOrOpts.inv ?? false;
    } else {
      c = cutoffOrOpts;
      k = gain;
      inverse = inv;
    }
    return withWasmInput(mod, image, (ptr, dt, sh) =>
      readOutputArray(mod, mod.exposure_adjust(ptr, dt, sh, 2, c, k, inverse)),
    );
  }

  function rescale_intensity(
    image: ArrayInput,
    inRangeOrOpts: RangeSpec | { in_range?: RangeSpec; out_range?: RangeSpec } = 'image',
    out_range: RangeSpec = 'dtype',
  ): NDArray {
    let inRange: RangeSpec = 'image';
    let outRange: RangeSpec = 'dtype';
    if (
      typeof inRangeOrOpts === 'object' &&
      !Array.isArray(inRangeOrOpts) &&
      inRangeOrOpts !== null
    ) {
      const o = inRangeOrOpts as { in_range?: RangeSpec; out_range?: RangeSpec };
      inRange = o.in_range ?? 'image';
      outRange = o.out_range ?? 'dtype';
    } else {
      inRange = inRangeOrOpts as RangeSpec;
      outRange = out_range;
    }

    const arr = asNDArray(image);
    const needBounds = inRange === 'image' || outRange === 'image';
    let bounds: [number, number] = [0, 1];
    try {
      if (needBounds && arr.size > 0) {
        const vec = withInputBuffer(mod, arr, (ptr, dt, sh) =>
          mod.exposure_intensity_bounds(ptr, dt, sh),
        );
        try {
          bounds = [vec.get(0), vec.get(1)];
        } finally {
          vec.delete();
        }
      }
      const dRange = dtypeRange(arr.dtype);
      const resolveSpec = (spec: RangeSpec, clipNegative = false): [number, number] => {
        if (spec === 'image') return bounds;
        if (spec === 'dtype') return [clipNegative ? Math.max(0, dRange[0]) : dRange[0], dRange[1]];
        return [Number(spec[0]), Number(spec[1])];
      };
      const [imin, imax] = resolveSpec(inRange, false);
      const [omin, omax] = resolveSpec(outRange, imin >= 0);
      const floatOutput = typeof outRange !== 'string';
      return withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(mod, mod.exposure_rescale_intensity(ptr, dt, sh, imin, imax, omin, omax, floatOutput)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function histogram(
    image: ArrayInput,
    nbinsOrOpts: number | {
      nbins?: number;
      source_range?: 'image' | 'dtype';
      normalize?: boolean;
      channel_axis?: number | null;
      channelAxis?: number | null;
    } = 256,
    source_range: 'image' | 'dtype' = 'image',
    normalize = false,
    options?: { channel_axis?: number | null; channelAxis?: number | null },
  ): [NDArray, NDArray] {
    let bins = 256;
    let srcRange: 'image' | 'dtype' = 'image';
    let norm = false;
    let channelAxis: number | null | undefined = null;

    if (typeof nbinsOrOpts === 'object' && nbinsOrOpts !== null) {
      bins = nbinsOrOpts.nbins ?? 256;
      srcRange = nbinsOrOpts.source_range ?? 'image';
      norm = nbinsOrOpts.normalize ?? false;
      channelAxis = nbinsOrOpts.channel_axis ?? nbinsOrOpts.channelAxis ?? null;
    } else {
      bins = nbinsOrOpts;
      srcRange = source_range;
      norm = normalize;
      channelAxis = options?.channel_axis ?? options?.channelAxis ?? null;
    }

    if (srcRange !== 'image' && srcRange !== 'dtype') {
      throw new Error(`Wrong value for the \`source_range\` argument: ${srcRange}`);
    }

    const raw = asNDArray(image);
    try {
      if (channelAxis === null || channelAxis === undefined) {
        const res = withInputBuffer(mod, raw, (ptr, dt, sh) =>
          readOutputArrayList(
            mod,
            mod.exposure_histogram(ptr, dt, sh, bins, srcRange === 'dtype', norm, false, false, 0, 0),
          ),
        );
        return [res[0], res[1]];
      }

      const axis = resolveChannelAxis(channelAxis, raw.ndim);
      const moved = axis === raw.ndim - 1 ? raw : raw.moveaxis(axis, -1);
      const nChannels = moved.shape[moved.ndim - 1];
      const spatialShape = moved.shape.slice(0, -1);
      const pixels = moved.size / nChannels;

      let rMin = 0, rMax = 1;
      let hasExplicit = false;
      if (srcRange === 'dtype') {
        [rMin, rMax] = dtypeRange(moved.dtype);
        hasExplicit = moved.dtype !== 'uint8';
      } else {
        const bVec = withInputBuffer(mod, moved, (ptr, dt, sh) =>
          mod.exposure_intensity_bounds(ptr, dt, sh),
        );
        try {
          rMin = bVec.get(0);
          rMax = bVec.get(1);
        } finally {
          bVec.delete();
        }
        hasExplicit = true;
      }

      const hists: NDArray[] = [];
      let centers: NDArray | null = null;
      for (let c = 0; c < nChannels; ++c) {
        const chBuf = allocTypedArray(moved.dtype, pixels);
        for (let i = 0; i < pixels; ++i) {
          (chBuf as any)[i] = (moved.data as any)[i * nChannels + c];
        }
        const chArr = new NDArray(chBuf, spatialShape, moved.dtype);
        const res = withInputBuffer(mod, chArr, (ptr, dt, sh) =>
          readOutputArrayList(
            mod,
            mod.exposure_histogram(ptr, dt, sh, bins, srcRange === 'dtype', norm, false, hasExplicit, rMin, rMax),
          ),
        );
        hists.push(res[0]);
        centers = res[1];
      }
      if (!centers) {
        throw new Error('Cannot compute histogram for 0 channels');
      }
      const binCount = hists[0].size;
      const outDt = hists[0].dtype;
      const stacked = allocTypedArray(outDt, nChannels * binCount);
      for (let c = 0; c < nChannels; ++c) {
        for (let b = 0; b < binCount; ++b) {
          (stacked as any)[c * binCount + b] = (hists[c].data as any)[b];
        }
      }
      return [new NDArray(stacked, [nChannels, binCount], outDt), centers];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function cumulative_distribution(
    image: ArrayInput,
    nbinsOrOpts: number | { nbins?: number } = 256,
  ): [NDArray, NDArray] {
    const bins = typeof nbinsOrOpts === 'object' && nbinsOrOpts !== null ? (nbinsOrOpts.nbins ?? 256) : nbinsOrOpts;
    try {
      const res = withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArrayList(
          mod,
          mod.exposure_histogram(ptr, dt, sh, bins, false, false, true, false, 0, 0),
        ),
      );
      return [res[0], res[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function equalize_hist(
    image: ArrayInput,
    nbinsOrOpts: number | { nbins?: number; mask?: ArrayInput | null } = 256,
    mask: ArrayInput | null = null,
  ): NDArray {
    let bins = 256;
    let m: ArrayInput | null | undefined = mask;
    if (typeof nbinsOrOpts === 'object' && nbinsOrOpts !== null) {
      bins = nbinsOrOpts.nbins ?? 256;
      m = nbinsOrOpts.mask ?? null;
    } else {
      bins = nbinsOrOpts;
    }
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        withOptionalInputBuffer(mod, m, (mptr, mdt, msh) =>
          readOutputArray(mod, mod.exposure_equalize_hist(ptr, dt, sh, bins, mptr, mdt, msh)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function equalize_adapthist(
    image: ArrayInput,
    kernelOrOpts: number | readonly number[] | null | {
      kernel_size?: number | readonly number[] | null;
      clip_limit?: number;
      nbins?: number;
    } = null,
    clip_limit = 0.01,
    nbins = 256,
  ): NDArray {
    let kSize: number | readonly number[] | null | undefined = null;
    let clip = 0.01;
    let bins = 256;

    if (
      typeof kernelOrOpts === 'object' &&
      kernelOrOpts !== null &&
      !Array.isArray(kernelOrOpts)
    ) {
      const o = kernelOrOpts as {
        kernel_size?: number | readonly number[] | null;
        clip_limit?: number;
        nbins?: number;
      };
      kSize = o.kernel_size ?? null;
      clip = o.clip_limit ?? 0.01;
      bins = o.nbins ?? 256;
    } else {
      kSize = kernelOrOpts as number | readonly number[] | null;
      clip = clip_limit;
      bins = nbins;
    }

    const arr = asNDArray(image);

    // Handle 3D RGB/RGBA images by equalizing V channel in HSV space.
    if (arr.ndim === 3 && (arr.shape[2] === 3 || arr.shape[2] === 4)) {
      const [h, w, ch] = arr.shape;
      const pixels = h * w;
      let rgbArr: NDArray;
      if (ch === 3) {
        rgbArr = arr;
      } else {
        const rgbBuf = allocTypedArray(arr.dtype, pixels * 3);
        for (let i = 0; i < pixels; ++i) {
          (rgbBuf as any)[3 * i] = (arr.data as any)[4 * i];
          (rgbBuf as any)[3 * i + 1] = (arr.data as any)[4 * i + 1];
          (rgbBuf as any)[3 * i + 2] = (arr.data as any)[4 * i + 2];
        }
        rgbArr = new NDArray(rgbBuf, [h, w, 3], arr.dtype);
      }
      try {
        const hsv = withInputBuffer(mod, rgbArr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.color_perceptual(ptr, dt, sh, 0, 1.0, 1.0, 1.0)),
        );
        const vBuf = allocTypedArray(hsv.dtype, pixels);
        for (let i = 0; i < pixels; ++i) {
          (vBuf as any)[i] = (hsv.data as any)[3 * i + 2];
        }
        const vEq = equalize_adapthist(new NDArray(vBuf, [h, w], hsv.dtype), kSize, clip, bins);
        for (let i = 0; i < pixels; ++i) {
          (hsv.data as any)[3 * i + 2] = (vEq.data as any)[i];
        }
        return withInputBuffer(mod, hsv, (ptr, dt, sh) =>
          readOutputArray(mod, mod.color_perceptual(ptr, dt, sh, 1, 1.0, 1.0, 1.0)),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    let kernel: number[];
    if (kSize === null || kSize === undefined) {
      kernel = arr.shape.map((s) => Math.max(Math.floor(s / 8), 1));
    } else if (typeof kSize === 'number') {
      kernel = arr.shape.map(() => Math.trunc(kSize as number));
    } else {
      if (kSize.length !== arr.ndim) {
        throw new Error(`Incorrect value of \`kernel_size\`: [${kSize.join(', ')}]`);
      }
      kernel = kSize.map((v) => Math.trunc(v));
    }

    try {
      const kVec = toVecDouble(mod, kernel);
      try {
        return withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.exposure_clahe(ptr, dt, sh, kVec, clip, bins)),
        );
      } finally {
        kVec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function is_low_contrast(
    image: ArrayInput,
    fractionOrOpts: number | {
      fraction_threshold?: number;
      lower_percentile?: number;
      upper_percentile?: number;
      method?: string;
    } = 0.05,
    lower_percentile = 1,
    upper_percentile = 99,
    _method = 'linear',
  ): boolean {
    let frac = 0.05, lo = 1, hi = 99;
    if (typeof fractionOrOpts === 'object' && fractionOrOpts !== null) {
      frac = fractionOrOpts.fraction_threshold ?? 0.05;
      lo = fractionOrOpts.lower_percentile ?? 1;
      hi = fractionOrOpts.upper_percentile ?? 99;
    } else {
      frac = fractionOrOpts;
      lo = lower_percentile;
      hi = upper_percentile;
    }
    return withWasmInput(mod, image, (ptr, dt, sh) =>
      Boolean(mod.exposure_is_low_contrast(ptr, dt, sh, frac, lo, hi)),
    );
  }

  function match_histograms(
    image: ArrayInput,
    reference: ArrayInput,
    options?: { channel_axis?: number | null; channelAxis?: number | null },
  ): NDArray {
    const channelAxis = options?.channel_axis ?? options?.channelAxis ?? null;
    const rawImg = asNDArray(image);
    const rawRef = asNDArray(reference);
    if (rawImg.ndim !== rawRef.ndim) {
      throw new Error('Image and reference must have the same number of channels.');
    }
    const multichannel = channelAxis !== null && channelAxis !== undefined;
    let imgMoved = rawImg;
    let refMoved = rawRef;
    let normAxis = -1;
    if (multichannel) {
      normAxis = resolveChannelAxis(channelAxis!, rawImg.ndim);
      if (normAxis !== rawImg.ndim - 1) {
        imgMoved = rawImg.moveaxis(normAxis, -1);
        refMoved = refMoved === rawImg ? imgMoved : rawRef.moveaxis(normAxis, -1);
      }
    }
    try {
      const sharedSlice =
        imgMoved === refMoved ||
        (imgMoved.dtype === refMoved.dtype &&
          imgMoved.data.buffer === refMoved.data.buffer &&
          imgMoved.data.byteOffset === refMoved.data.byteOffset &&
          imgMoved.data.byteLength === refMoved.data.byteLength);
      const out = withInputBuffer(mod, imgMoved, (sp, sdt, ssh) => {
        if (!sharedSlice) {
          return withInputBuffer(mod, refMoved, (rp, rdt, rsh) =>
            readOutputArray(mod, mod.exposure_match_histograms(sp, sdt, ssh, rp, rdt, rsh, multichannel)),
          );
        }

        const sameShape =
          imgMoved.shape.length === refMoved.shape.length &&
          imgMoved.shape.every((size, axis) => size === refMoved.shape[axis]);
        if (sameShape) {
          return readOutputArray(mod, mod.exposure_match_histograms(sp, sdt, ssh, sp, sdt, ssh, multichannel));
        }

        const rsh = toVecDouble(mod, refMoved.shape);
        try {
          return readOutputArray(mod, mod.exposure_match_histograms(sp, sdt, ssh, sp, sdt, rsh, multichannel));
        } finally {
          rsh.delete();
        }
      });
      return multichannel && normAxis !== rawImg.ndim - 1 ? out.moveaxis(-1, normAxis) : out;
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function parseRangesFlat(
    ranges: readonly (readonly [number, number])[] | readonly [number, number] | null | undefined,
  ): { flat: number[]; hasRanges: boolean } {
    if (ranges === null || ranges === undefined) {
      return { flat: [], hasRanges: false };
    }
    if (!Array.isArray(ranges)) {
      throw new Error('ranges must be null or a sequence of [low, high] pairs');
    }
    if (
      ranges.length === 2 &&
      typeof ranges[0] === 'number' &&
      typeof ranges[1] === 'number'
    ) {
      return { flat: [Number(ranges[0]), Number(ranges[1])], hasRanges: true };
    }
    const flat: number[] = [];
    for (const pair of ranges) {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new Error('each range entry must be a [low, high] pair');
      }
      flat.push(Number(pair[0]), Number(pair[1]));
    }
    return { flat, hasRanges: true };
  }

  function histogram_nd(
    image: ArrayInput,
    binsOrOpts:
      | number
      | readonly number[]
      | {
          bins?: number | readonly number[];
          ranges?: readonly (readonly [number, number])[] | readonly [number, number] | null;
          mask?: ArrayInput | null;
          density?: boolean;
        } = 16,
    rangesOrOpts?:
      | readonly (readonly [number, number])[]
      | readonly [number, number]
      | {
          ranges?: readonly (readonly [number, number])[] | readonly [number, number] | null;
          mask?: ArrayInput | null;
          density?: boolean;
        }
      | null,
    maskArg: ArrayInput | null = null,
    densityArg = false,
  ): [NDArray, NDArray[]] {
    let binsSpec: number | readonly number[] = 16;
    let rangesSpec: readonly (readonly [number, number])[] | readonly [number, number] | null | undefined = null;
    let maskSpec: ArrayInput | null | undefined = maskArg;
    let densityVal = densityArg;

    if (isOptionsObject(binsOrOpts)) {
      const o = binsOrOpts as {
        bins?: number | readonly number[];
        ranges?: readonly (readonly [number, number])[] | readonly [number, number] | null;
        mask?: ArrayInput | null;
        density?: boolean;
      };
      binsSpec = o.bins ?? 16;
      rangesSpec = o.ranges ?? null;
      maskSpec = o.mask ?? null;
      densityVal = Boolean(o.density ?? false);
    } else {
      binsSpec = binsOrOpts;
      if (isOptionsObject(rangesOrOpts)) {
        const o = rangesOrOpts as {
          ranges?: readonly (readonly [number, number])[] | readonly [number, number] | null;
          mask?: ArrayInput | null;
          density?: boolean;
        };
        rangesSpec = o.ranges ?? null;
        maskSpec = o.mask ?? null;
        densityVal = Boolean(o.density ?? false);
      } else {
        rangesSpec = rangesOrOpts ?? null;
      }
    }

    const binsList =
      typeof binsSpec === 'number'
        ? [binsSpec]
        : Array.from(binsSpec, (v) => Number(v));
    const { flat: rangesFlat, hasRanges } = parseRangesFlat(rangesSpec);
    const hasMask = maskSpec !== null && maskSpec !== undefined;

    try {
      const binsVec = toVecDouble(mod, binsList);
      const rangesVec = toVecDouble(mod, rangesFlat);
      try {
        const res = withInputBuffer(mod, image, (ptr, dt, sh) =>
          withOptionalInputBuffer(mod, maskSpec, (mPtr, mDt, mSh) =>
            readOutputArrayList(
              mod,
              mod.exposure_histogram_nd(
                ptr, dt, sh,
                binsVec,
                rangesVec, hasRanges,
                mPtr, mDt, mSh, hasMask,
                densityVal,
              ),
            ),
          ),
        );
        return [res[0], res.slice(1)];
      } finally {
        rangesVec.delete();
        binsVec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function backproject_histogram(
    image: ArrayInput,
    hist: ArrayInput,
    rangesOrOpts?:
      | readonly (readonly [number, number])[]
      | readonly [number, number]
      | {
          ranges?: readonly (readonly [number, number])[] | readonly [number, number] | null;
          scale?: number;
        }
      | null,
    scale = 1.0,
  ): NDArray {
    let rangesSpec: readonly (readonly [number, number])[] | readonly [number, number] | null | undefined = null;
    let scaleVal = scale;
    if (isOptionsObject(rangesOrOpts)) {
      const o = rangesOrOpts as {
        ranges?: readonly (readonly [number, number])[] | readonly [number, number] | null;
        scale?: number;
      };
      rangesSpec = o.ranges ?? null;
      scaleVal = Number(o.scale ?? 1.0);
    } else {
      rangesSpec = rangesOrOpts ?? null;
    }

    const { flat: rangesFlat, hasRanges } = parseRangesFlat(rangesSpec);
    try {
      const rangesVec = toVecDouble(mod, rangesFlat);
      try {
        return withInputBuffer(mod, image, (iPtr, iDt, iSh) =>
          withInputBuffer(mod, hist, (hPtr, hDt, hSh) =>
            readOutputArray(
              mod,
              mod.exposure_backproject_histogram(
                iPtr, iDt, iSh,
                hPtr, hDt, hSh,
                rangesVec, hasRanges,
                scaleVal,
              ),
            ),
          ),
        );
      } finally {
        rangesVec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    adjust_gamma,
    adjust_log,
    adjust_sigmoid,
    backproject_histogram,
    cumulative_distribution,
    equalize_adapthist,
    equalize_hist,
    histogram,
    histogram_nd,
    is_low_contrast,
    match_histograms,
    rescale_intensity,
  };
}
