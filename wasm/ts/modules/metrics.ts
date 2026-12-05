import { resolveChannelAxis } from '../helpers.js';
import {
  NDArray,
  allocTypedArray,
  asNDArray,
  readOutputArrayList,
  toVecDouble,
  translateWasmError,
  withInputBuffer,
} from '../ndarray.js';
import { AnyTypedArray, SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export interface CSRMatrix {
  shape: [number, number];
  indptr: NDArray;
  indices: NDArray;
  data: NDArray;
  sparse_type: 'matrix' | 'array';
  toDense(): NDArray;
}

export interface StructuralSimilarityOptions {
  win_size?: number | null;
  gradient?: boolean;
  data_range?: number | null;
  channel_axis?: number | null;
  channelAxis?: number | null;
  gaussian_weights?: boolean;
  full?: boolean;
  use_sample_covariance?: boolean;
  K1?: number;
  K2?: number;
  sigma?: number;
}

export interface ContingencyTableOptions {
  ignore_labels?: readonly number[] | null;
  normalize?: boolean;
  sparse_type?: 'matrix' | 'array';
}

export interface AdaptedRandErrorOptions {
  image_true?: ArrayInput | null;
  image_test?: ArrayInput | null;
  table?: CSRMatrix | null;
  ignore_labels?: readonly number[] | null;
  alpha?: number;
}

export interface VariationOfInformationOptions {
  image0?: ArrayInput | null;
  image1?: ArrayInput | null;
  table?: CSRMatrix | null;
  ignore_labels?: readonly number[] | null;
}

function makeCSRMatrix(
  rows: number,
  cols: number,
  indptr: NDArray,
  indices: NDArray,
  data: NDArray,
  sparse_type: 'matrix' | 'array',
): CSRMatrix {
  return {
    shape: [rows, cols],
    indptr,
    indices,
    data,
    sparse_type,
    toDense(): NDArray {
      const buf = new Float64Array(rows * cols);
      for (let r = 0; r < rows; ++r) {
        const beg = Number((indptr.data as any)[r]);
        const end = Number((indptr.data as any)[r + 1]);
        for (let k = beg; k < end; ++k) {
          const c = Number((indices.data as any)[k]);
          buf[r * cols + c] += Number((data.data as any)[k]);
        }
      }
      return new NDArray(buf, [rows, cols], 'float64');
    },
  };
}

function extractChannel2D(arr: NDArray, chIndex: number, nCh: number): NDArray {
  const [h, w] = arr.shape;
  const n = h * w;
  const buf = allocTypedArray(arr.dtype, n);
  for (let i = 0; i < n; ++i) {
    (buf as any)[i] = (arr.data as any)[i * nCh + chIndex];
  }
  return new NDArray(buf, [h, w], arr.dtype);
}

export function createMetricsModule(mod: SlimCVWasmModule) {
  function mean_squared_error(image0: ArrayInput, image1: ArrayInput): number {
    try {
      return withInputBuffer(mod, image0, (p0, dt0, sh0) =>
        withInputBuffer(mod, image1, (p1, dt1, sh1) =>
          Number(mod.metrics_mean_squared_error(p0, dt0, sh0, p1, dt1, sh1)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function normalized_root_mse(
    image_true: ArrayInput,
    image_test: ArrayInput,
    normOrOpts: string | { normalization?: string } = 'euclidean',
  ): number {
    const normalization =
      typeof normOrOpts === 'object' && normOrOpts !== null
        ? (normOrOpts.normalization ?? 'euclidean')
        : normOrOpts;
    try {
      return withInputBuffer(mod, image_true, (p0, dt0, sh0) =>
        withInputBuffer(mod, image_test, (p1, dt1, sh1) =>
          Number(mod.metrics_normalized_root_mse(p0, dt0, sh0, p1, dt1, sh1, normalization)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function peak_signal_noise_ratio(
    image_true: ArrayInput,
    image_test: ArrayInput,
    drOrOpts: number | null | { data_range?: number | null } = null,
  ): number {
    const dr =
      typeof drOrOpts === 'object' && drOrOpts !== null
        ? (drOrOpts.data_range ?? null)
        : drOrOpts;
    const hasDr = dr !== null && dr !== undefined;
    try {
      return withInputBuffer(mod, image_true, (p0, dt0, sh0) =>
        withInputBuffer(mod, image_test, (p1, dt1, sh1) =>
          Number(mod.metrics_peak_signal_noise_ratio(p0, dt0, sh0, p1, dt1, sh1, hasDr, hasDr ? Number(dr) : 0)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function normalized_mutual_information(
    image0: ArrayInput,
    image1: ArrayInput,
    binsOrOpts: number | readonly [number, number] | { bins?: number | readonly [number, number] } = 100,
  ): number {
    let binsVal: number | readonly [number, number] = 100;
    if (typeof binsOrOpts === 'object' && binsOrOpts !== null && !Array.isArray(binsOrOpts)) {
      binsVal = (binsOrOpts as { bins?: number | readonly [number, number] }).bins ?? 100;
    } else {
      binsVal = binsOrOpts as number | readonly [number, number];
    }
    const [b0, b1] = Array.isArray(binsVal) ? [binsVal[0], binsVal[1]] : [Number(binsVal), Number(binsVal)];
    try {
      return withInputBuffer(mod, image0, (p0, dt0, sh0) =>
        withInputBuffer(mod, image1, (p1, dt1, sh1) =>
          Number(mod.metrics_normalized_mutual_information(p0, dt0, sh0, p1, dt1, sh1, b0 | 0, b1 | 0)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function hausdorff_distance(
    image0: ArrayInput,
    image1: ArrayInput,
    methodOrOpts: string | { method?: string } = 'standard',
  ): number {
    const method =
      typeof methodOrOpts === 'object' && methodOrOpts !== null
        ? (methodOrOpts.method ?? 'standard')
        : methodOrOpts;
    if (method !== 'standard' && method !== 'modified') {
      throw new Error(`unrecognized method ${method}`);
    }
    try {
      return withInputBuffer(mod, image0, (p0, dt0, sh0) =>
        withInputBuffer(mod, image1, (p1, dt1, sh1) =>
          Number(mod.metrics_hausdorff_distance(p0, dt0, sh0, p1, dt1, sh1, method === 'modified')),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function hausdorff_pair(image0: ArrayInput, image1: ArrayInput): [number[], number[]] {
    try {
      const res = withInputBuffer(mod, image0, (p0, dt0, sh0) =>
        withInputBuffer(mod, image1, (p1, dt1, sh1) =>
          readOutputArrayList(mod, mod.metrics_hausdorff_pair(p0, dt0, sh0, p1, dt1, sh1)),
        ),
      );
      const p0Coords = Array.from(res[0].data as Int32Array);
      const p1Coords = Array.from(res[1].data as Int32Array);
      return [p0Coords, p1Coords];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function structural_similarity(
    im1: ArrayInput,
    im2: ArrayInput,
    options: StructuralSimilarityOptions = {},
  ): number | [number, NDArray] | [number, NDArray, NDArray] {
    const winSize = options.win_size ?? 0;
    const gradient = options.gradient ?? false;
    const hasDataRange = options.data_range !== null && options.data_range !== undefined;
    const dataRange = hasDataRange ? Number(options.data_range) : 0;
    const channelAxis = options.channel_axis ?? options.channelAxis ?? null;
    const gaussianWeights = options.gaussian_weights ?? false;
    const full = options.full ?? false;
    const useSampleCov = options.use_sample_covariance ?? true;
    const k1 = options.K1 ?? 0.01;
    const k2 = options.K2 ?? 0.03;
    const sigma = options.sigma ?? 1.5;

    const a1 = asNDArray(im1);
    const a2 = im2 === im1 ? a1 : asNDArray(im2);
    const sameShape = (x: NDArray, y: NDArray): boolean =>
      x.ndim === y.ndim && x.shape.every((d, i) => d === y.shape[i]);
    if (!sameShape(a1, a2)) {
      throw new Error('Input images must have the same dimensions.');
    }

    const sharesInputBuffer = (x: NDArray, y: NDArray): boolean =>
      x === y || (x.data === y.data && x.dtype === y.dtype && sameShape(x, y));

    const run2D = (x: NDArray, y: NDArray) => {
      const sameBuf = sharesInputBuffer(x, y);
      const res = withInputBuffer(mod, x, (p0, dt0, sh0) => {
        const run = (p1: typeof p0, dt1: typeof dt0, sh1: typeof sh0) =>
          readOutputArrayList(
            mod,
            mod.metrics_structural_similarity(
              p0, dt0, sh0, p1, dt1, sh1,
              winSize, hasDataRange, dataRange,
              gaussianWeights, useSampleCov, k1, k2, sigma,
              gradient, full,
            ),
          );
        return sameBuf ? run(p0, dt0, sh0) : withInputBuffer(mod, y, run);
      });
      const score = Number((res[0].data as Float64Array)[0]);
      const gradArr = gradient ? res[1] : undefined;
      const fullArr = full ? res[gradient ? 2 : 1] : undefined;
      return { score, gradArr, fullArr };
    };

    try {
      if (channelAxis === null || channelAxis === undefined) {
        const { score, gradArr, fullArr } = run2D(a1, a2);
        if (gradient && full) return [score, gradArr!, fullArr!];
        if (gradient) return [score, gradArr!];
        if (full) return [score, fullArr!];
        return score;
      }

      const normAxis = resolveChannelAxis(channelAxis, a1.ndim);
      const channelsLast = normAxis === a1.ndim - 1;
      const m1 = channelsLast ? a1 : a1.moveaxis(normAxis, -1);
      const m2 = sharesInputBuffer(a1, a2) ? m1 : channelsLast ? a2 : a2.moveaxis(normAxis, -1);
      if (m1.ndim !== 3) {
        throw new Error('structural_similarity with channel_axis expects 3D (H, W, C) images');
      }
      const [h, w, nch] = m1.shape;
      if (nch <= 0) {
        throw new Error('channel_axis must have at least 1 channel');
      }

      let scoreSum = 0;
      const gradData = gradient ? new Float64Array(h * w * nch) : null;
      const fullData = full ? new Float64Array(h * w * nch) : null;
      for (let ch = 0; ch < nch; ++ch) {
        const c1 = extractChannel2D(m1, ch, nch);
        const c2 = m1 === m2 ? c1 : extractChannel2D(m2, ch, nch);
        const { score, gradArr, fullArr } = run2D(c1, c2);
        scoreSum += score;
        if (gradData && gradArr) {
          const g = gradArr.data as Float64Array;
          for (let i = 0; i < h * w; ++i) gradData[i * nch + ch] = g[i];
        }
        if (fullData && fullArr) {
          const f = fullArr.data as Float64Array;
          for (let i = 0; i < h * w; ++i) fullData[i * nch + ch] = f[i];
        }
      }
      const meanScore = scoreSum / nch;
      const restore = (buf: Float64Array): NDArray => {
        const arr = new NDArray(buf, [h, w, nch], 'float64');
        return channelsLast ? arr : arr.moveaxis(-1, normAxis);
      };
      if (gradient && full) return [meanScore, restore(gradData!), restore(fullData!)];
      if (gradient) return [meanScore, restore(gradData!)];
      if (full) return [meanScore, restore(fullData!)];
      return meanScore;
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function contingency_table(
    im_true: ArrayInput,
    im_test: ArrayInput,
    options: ContingencyTableOptions = {},
  ): CSRMatrix {
    const ignored = options.ignore_labels ?? [];
    const normalize = options.normalize ?? false;
    const sparseType = options.sparse_type ?? 'matrix';
    if (sparseType !== 'matrix' && sparseType !== 'array') {
      throw new Error(`\`sparse_type\` must be 'array' or 'matrix', got ${sparseType}`);
    }
    try {
      const ignVec = toVecDouble(mod, ignored);
      try {
        const res = withInputBuffer(mod, im_true, (p0, dt0, sh0) =>
          withInputBuffer(mod, im_test, (p1, dt1, sh1) =>
            readOutputArrayList(mod, mod.metrics_contingency_table(p0, dt0, sh0, p1, dt1, sh1, ignVec, normalize)),
          ),
        );
        const shapeArr = res[0].data as Int32Array;
        return makeCSRMatrix(shapeArr[0], shapeArr[1], res[1], res[2], res[3], sparseType);
      } finally {
        ignVec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function adapted_rand_error(
    imageTrueOrOpts: ArrayInput | AdaptedRandErrorOptions | null = null,
    image_test: ArrayInput | null = null,
    options?: { table?: CSRMatrix | null; ignore_labels?: readonly number[] | null; alpha?: number },
  ): [number, number, number] {
    let imTrue: ArrayInput | null | undefined;
    let imTest: ArrayInput | null | undefined = image_test;
    let table: CSRMatrix | null | undefined = options?.table ?? null;
    let ignoreLabels: readonly number[] = options?.ignore_labels ?? [0];
    let alpha = options?.alpha ?? 0.5;

    if (
      imageTrueOrOpts !== null &&
      typeof imageTrueOrOpts === 'object' &&
      !(imageTrueOrOpts instanceof NDArray) &&
      !Array.isArray(imageTrueOrOpts) &&
      !ArrayBuffer.isView(imageTrueOrOpts)
    ) {
      const o = imageTrueOrOpts as AdaptedRandErrorOptions;
      imTrue = o.image_true ?? null;
      imTest = o.image_test ?? null;
      table = o.table ?? null;
      ignoreLabels = o.ignore_labels ?? [0];
      alpha = o.alpha ?? 0.5;
    } else {
      imTrue = imageTrueOrOpts as ArrayInput | null;
    }

    if (imTrue !== null && imTrue !== undefined && imTest !== null && imTest !== undefined) {
      const a0 = asNDArray(imTrue);
      const a1 = asNDArray(imTest);
      if (a0.ndim !== a1.ndim || !a0.shape.every((d, i) => d === a1.shape[i])) {
        throw new Error('Input images must have the same dimensions.');
      }
    }

    try {
      if (table !== null && table !== undefined) {
        const [rows, cols] = table.shape;
        const vec = withInputBuffer(mod, table.indptr, (ipp, ipdt, ipsh) =>
          withInputBuffer(mod, table.indices, (idp, iddt, idsh) =>
            withInputBuffer(mod, table.data, (dp, ddt, dsh) =>
              mod.metrics_adapted_rand_error_from_table(ipp, ipdt, ipsh, idp, iddt, idsh, dp, ddt, dsh, rows, cols, alpha),
            ),
          ),
        );
        try {
          return [vec.get(0), vec.get(1), vec.get(2)];
        } finally {
          vec.delete();
        }
      }
      if (imTrue === null || imTrue === undefined || imTest === null || imTest === undefined) {
        throw new Error('adapted_rand_error requires either (image_true, image_test) or table');
      }
      const ignVec = toVecDouble(mod, ignoreLabels ?? []);
      try {
        const vec = withInputBuffer(mod, imTrue, (p0, dt0, sh0) =>
          withInputBuffer(mod, imTest!, (p1, dt1, sh1) =>
            mod.metrics_adapted_rand_error_from_images(p0, dt0, sh0, p1, dt1, sh1, ignVec, alpha),
          ),
        );
        try {
          return [vec.get(0), vec.get(1), vec.get(2)];
        } finally {
          vec.delete();
        }
      } finally {
        ignVec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function variation_of_information(
    image0OrOpts: ArrayInput | VariationOfInformationOptions | null = null,
    image1: ArrayInput | null = null,
    options?: { table?: CSRMatrix | null; ignore_labels?: readonly number[] | null },
  ): [number, number] {
    let im0: ArrayInput | null | undefined;
    let im1: ArrayInput | null | undefined = image1;
    let table: CSRMatrix | null | undefined = options?.table ?? null;
    let ignoreLabels: readonly number[] = options?.ignore_labels ?? [];

    if (
      image0OrOpts !== null &&
      typeof image0OrOpts === 'object' &&
      !(image0OrOpts instanceof NDArray) &&
      !Array.isArray(image0OrOpts) &&
      !ArrayBuffer.isView(image0OrOpts)
    ) {
      const o = image0OrOpts as VariationOfInformationOptions;
      im0 = o.image0 ?? null;
      im1 = o.image1 ?? null;
      table = o.table ?? null;
      ignoreLabels = o.ignore_labels ?? [];
    } else {
      im0 = image0OrOpts as ArrayInput | null;
    }

    if (im0 !== null && im0 !== undefined && im1 !== null && im1 !== undefined) {
      const a0 = asNDArray(im0);
      const a1 = asNDArray(im1);
      if (a0.ndim !== a1.ndim || !a0.shape.every((d, i) => d === a1.shape[i])) {
        throw new Error('Input images must have the same dimensions.');
      }
    }

    try {
      if (table !== null && table !== undefined) {
        const [rows, cols] = table.shape;
        const vec = withInputBuffer(mod, table.indptr, (ipp, ipdt, ipsh) =>
          withInputBuffer(mod, table.indices, (idp, iddt, idsh) =>
            withInputBuffer(mod, table.data, (dp, ddt, dsh) =>
              mod.metrics_variation_of_information_from_table(ipp, ipdt, ipsh, idp, iddt, idsh, dp, ddt, dsh, rows, cols),
            ),
          ),
        );
        try {
          return [vec.get(0), vec.get(1)];
        } finally {
          vec.delete();
        }
      }
      if (im0 === null || im0 === undefined || im1 === null || im1 === undefined) {
        throw new Error('variation_of_information requires either (image0, image1) or table');
      }
      const ignVec = toVecDouble(mod, ignoreLabels ?? []);
      try {
        const vec = withInputBuffer(mod, im0, (p0, dt0, sh0) =>
          withInputBuffer(mod, im1!, (p1, dt1, sh1) =>
            mod.metrics_variation_of_information_from_images(p0, dt0, sh0, p1, dt1, sh1, ignVec),
          ),
        );
        try {
          return [vec.get(0), vec.get(1)];
        } finally {
          vec.delete();
        }
      } finally {
        ignVec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    adapted_rand_error,
    contingency_table,
    hausdorff_distance,
    hausdorff_pair,
    mean_squared_error,
    normalized_mutual_information,
    normalized_root_mse,
    peak_signal_noise_ratio,
    structural_similarity,
    variation_of_information,
  };
}
