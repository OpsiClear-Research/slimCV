import {
  NDArray,
  asNDArray,
  allocTypedArray,
  callRawArrayOp,
  dtypeToCode,
  withInputBuffer,
  withOptionalInputBuffer,
  readOutputArray,
  readOutputArrayList,
  toVecDouble,
  toVecInt,
  translateWasmError,
  dtypeItemSize,
} from '../ndarray.js';
import { isOptionsObject } from '../helpers.js';
import { AnyTypedArray, DTypeName, SlimCVWasmModule } from '../types.js';

type ArrayLikeInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];
type FootprintItem = [ArrayLikeInput, number];
type FootprintInput = ArrayLikeInput | FootprintItem[] | null;

export type AlphaTreeMetric = 'l1' | 'linf' | 'l_inf' | 'l2';
export type ExtinctionAttribute = 'area' | 'volume' | 'dynamics';
export type ExtinctionExtrema = 'maxima' | 'minima' | 'max' | 'min';

export interface MinTreeOptions {
  connectivity?: number;
}

export interface AlphaTreeOptions {
  metric?: AlphaTreeMetric;
}

export interface WatershedCutsOptions {
  connectivity?: number;
}

export interface ExtinctionValuesOptions {
  attribute?: ExtinctionAttribute;
  connectivity?: number;
  extrema?: ExtinctionExtrema;
}

export interface ChordMorphologyOptions {
  mode?: string;
  cval?: number;
  out?: NDArray | null;
}

export interface NonflatMorphologyOptions {
  mode?: string;
  cval?: number;
  out?: NDArray | null;
}

export interface MedialAxis3DOptions {
  return_distance?: boolean;
}

export interface PruneSkeletonSpursOptions {
  min_length?: number;
  preserve_cycles?: boolean;
}

const MORPHOLOGY_OPS = [
  'erosion',
  'dilation',
  'opening',
  'closing',
  'white_tophat',
  'black_tophat',
  'binary_erosion',
  'binary_dilation',
  'binary_opening',
  'binary_closing',
] as const;

const MORPHOLOGY_MODES = [
  'reflect',
  'constant',
  'nearest',
  'mirror',
  'wrap',
  'max',
  'min',
  'ignore',
] as const;

const DEPRECATED = Symbol('DEPRECATED');

function isFootprintSequence(fp: unknown): fp is FootprintItem[] {
  return (
    Array.isArray(fp) &&
    fp.length > 0 &&
    Array.isArray(fp[0]) &&
    fp[0].length === 2 &&
    typeof fp[0][1] === 'number' &&
    !(typeof fp[0][0] === 'number')
  );
}

function decodeDecomposition(options: string | null | { decomposition?: string | null }): string | null {
  return isOptionsObject(options) ? (options.decomposition ?? null) : options;
}

function decodeRadiusOptions(
  strictOrOpts: boolean | { strict_radius?: boolean; decomposition?: string | null },
  decompositionArg: string | null,
): { strict_radius: boolean; decomposition: string | null } {
  if (isOptionsObject(strictOrOpts)) {
    return { strict_radius: strictOrOpts.strict_radius ?? true, decomposition: decodeDecomposition(strictOrOpts) };
  }
  return { strict_radius: strictOrOpts, decomposition: decompositionArg };
}

function writeOut(result: NDArray, out: NDArray | null | undefined): NDArray {
  if (!out) return result;
  if (out.shape.length !== result.shape.length || out.shape.some((d, i) => d !== result.shape[i])) {
    throw new Error(`output shape [${out.shape.join(', ')}] does not match expected [${result.shape.join(', ')}]`);
  }
  const converted = result.dtype === out.dtype ? result : result.astype(out.dtype);
  (out.data as any).set(converted.data);
  return out;
}

type MorphologyPlans = { flatOffsets: number[]; counts: number[]; iters: number[]; separable: number[] };
type FootprintPlanCacheEntry = {
  ndim: number;
  binary: boolean;
  size: number;
  shape: readonly number[];
  strides: readonly number[];
  dataType: object;
  bytes: Uint8Array;
  plans: MorphologyPlans;
};

const DEFAULT_NULL_MORPH_PLANS = new Map<number, MorphologyPlans>();
const FOOTPRINT_MORPH_PLANS = new WeakMap<object, FootprintPlanCacheEntry>();
const MAX_CACHED_FOOTPRINT_SIZE = 4096;

function buildMorphologyPlans(
  footprint: FootprintInput,
  ndim: number,
  binary: boolean,
): MorphologyPlans {
  if (footprint === null || footprint === undefined) {
    const cached = DEFAULT_NULL_MORPH_PLANS.get(ndim);
    if (cached !== undefined) {
      return cached;
    }
    const flatOffsets: number[] = [];
    const coords: number[][] = [];
    coords.push(new Array<number>(ndim).fill(0));
    for (let d = 0; d < ndim; ++d) {
      const neg = new Array<number>(ndim).fill(0);
      neg[d] = -1;
      coords.push(neg);
      const pos = new Array<number>(ndim).fill(0);
      pos[d] = 1;
      coords.push(pos);
    }
    coords.sort((a, b) => {
      for (let d = 0; d < ndim; ++d) {
        if (a[d] !== b[d]) return a[d] - b[d];
      }
      return 0;
    });
    for (const c of coords) {
      for (let d = 0; d < ndim; ++d) flatOffsets.push(c[d]);
    }
    const plan: MorphologyPlans = {
      flatOffsets,
      counts: [coords.length],
      iters: [1],
      separable: [ndim === 1 ? 1 : 0],
    };
    DEFAULT_NULL_MORPH_PLANS.set(ndim, plan);
    return plan;
  }

  const plans: MorphologyPlans = { flatOffsets: [], counts: [], iters: [], separable: [] };
  const { flatOffsets, counts, iters, separable } = plans;

  const sequence = isFootprintSequence(footprint);
  const seq: FootprintItem[] = sequence
    ? footprint
    : [[footprint as ArrayLikeInput, 1]];
  if (seq.length === 0) {
    throw new Error('footprint sequence cannot be empty');
  }

  const cacheKey = !sequence && (footprint instanceof NDArray || ArrayBuffer.isView(footprint))
    ? footprint
    : undefined;

  for (const [rawFp, repeats] of seq) {
    const fp = asNDArray(rawFp);
    if (fp.ndim !== ndim) {
      throw new Error(
        binary
          ? 'structure and input must have same dimensionality'
          : 'sequence argument must have length equal to input rank',
      );
    }
    if (fp.shape.some((s) => s === 0)) {
      throw new Error('All-zero footprint is not supported.');
    }

    const data = fp.data;
    const bytes = cacheKey !== undefined && fp.size <= MAX_CACHED_FOOTPRINT_SIZE && ArrayBuffer.isView(data)
      ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
      : undefined;
    const dataType = bytes === undefined ? undefined : Object.getPrototypeOf(data);
    if (cacheKey !== undefined && bytes !== undefined) {
      const cached = FOOTPRINT_MORPH_PLANS.get(cacheKey);
      if (cached !== undefined
        && cached.ndim === ndim
        && cached.binary === binary
        && cached.size === fp.size
        && cached.dataType === dataType
        && cached.shape.length === fp.shape.length
        && cached.strides.length === fp.strides.length
        && fp.shape.every((size, d) => size === cached.shape[d])
        && fp.strides.every((stride, d) => stride === cached.strides[d])
        && cached.bytes.length === bytes.length) {
        let i = 0;
        while (i < bytes.length && bytes[i] === cached.bytes[i]) {
          ++i;
        }
        if (i === bytes.length) {
          return cached.plans;
        }
      }
    }

    const centers = fp.shape.map((s) => {
      let c = Math.floor(s / 2);
      if (!binary && s % 2 === 0) c -= 1;
      return c;
    });

    let allTrue = true;
    let pts = 0;
    const fpData = fp.data as any;
    if (ndim === 2) {
      const rows = fp.shape[0];
      const cols = fp.shape[1];
      const cr = centers[0];
      const cc = centers[1];
      for (let r = 0; r < rows; ++r) {
        const base = r * cols;
        const dr = r - cr;
        for (let c = 0; c < cols; ++c) {
          if (Number(fpData[base + c]) === 0) {
            allTrue = false;
            continue;
          }
          ++pts;
          flatOffsets.push(dr, c - cc);
        }
      }
    } else {
      const strides = fp.strides;
      for (let idx = 0; idx < fp.size; ++idx) {
        const v = Number(fpData[idx]);
        if (v === 0) {
          allTrue = false;
          continue;
        }
        ++pts;
        let rem = idx;
        for (let d = 0; d < ndim; ++d) {
          const coord = Math.floor(rem / strides[d]);
          rem -= coord * strides[d];
          flatOffsets.push(coord - centers[d]);
        }
      }
    }
    if (pts === 0) {
      throw new Error('All-zero footprint is not supported.');
    }
    const allOdd = fp.shape.every((s) => s % 2 === 1);
    counts.push(pts);
    iters.push(repeats);
    separable.push(allTrue && allOdd ? 1 : 0);

    if (cacheKey !== undefined && bytes !== undefined) {
      FOOTPRINT_MORPH_PLANS.set(cacheKey, {
        ndim,
        binary,
        size: fp.size,
        shape: fp.shape.slice(),
        strides: fp.strides.slice(),
        dataType,
        bytes: new Uint8Array(bytes),
        plans,
      });
    }
  }

  return plans;
}

function defaultConnectivityFootprint(ndim: number, connectivity: number | null): NDArray {
  const conn = Math.max(1, connectivity === null ? ndim : connectivity);
  const shape = new Array<number>(ndim).fill(3);
  const out = NDArray.zeros(shape, 'bool');
  const strides = out.strides;
  for (let i = 0; i < out.size; ++i) {
    let rem = i;
    let l1 = 0;
    for (let d = 0; d < ndim; ++d) {
      const coord = Math.floor(rem / strides[d]);
      rem -= coord * strides[d];
      l1 += Math.abs(coord - 1);
    }
    (out.data as Uint8Array)[i] = l1 <= conn ? 1 : 0;
  }
  return out;
}

export function createMorphologyModule(mod: SlimCVWasmModule) {
  type DoubleVector = ReturnType<typeof toVecDouble>;
  type IntVector = ReturnType<typeof toVecInt>;
  type PlanVectors = [DoubleVector, IntVector, DoubleVector, IntVector];

  let cachedPlan: MorphologyPlans | undefined;
  let cachedVectors: PlanVectors | undefined;
  let inUse = false;

  function createPlanVectors(plans: MorphologyPlans): PlanVectors {
    let offsets: DoubleVector | undefined;
    let counts: IntVector | undefined;
    let iterations: DoubleVector | undefined;
    try {
      offsets = toVecDouble(mod, plans.flatOffsets);
      counts = toVecInt(mod, plans.counts);
      iterations = toVecDouble(mod, plans.iters);
      const separable = toVecInt(mod, plans.separable);
      return [offsets, counts, iterations, separable];
    } catch (err) {
      iterations?.delete();
      counts?.delete();
      offsets?.delete();
      throw err;
    }
  }

  function deletePlanVectors(vectors: PlanVectors): void {
    for (const vector of vectors) {
      vector.delete();
    }
  }

  function runMorphology(
    opName: (typeof MORPHOLOGY_OPS)[number],
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    mode = 'reflect',
    cval = 0.0,
  ): NDArray {
    const imgArr = asNDArray(image);
    const opIdx = MORPHOLOGY_OPS.indexOf(opName);
    const binary = opIdx >= 6;
    const validModes = binary ? MORPHOLOGY_MODES.slice(5) : MORPHOLOGY_MODES;
    if (!(validModes as readonly string[]).includes(mode)) {
      throw new Error(`unsupported mode, got '${mode}'`);
    }
    const modeIdx = MORPHOLOGY_MODES.indexOf(mode as any);
    const plans = buildMorphologyPlans(footprint, imgArr.ndim, binary);
    const outDtCode = out ? dtypeToCode(out.dtype) : (binary ? dtypeToCode('bool') : dtypeToCode(imgArr.dtype));

    const useCache = !inUse;
    if (useCache) {
      inUse = true;
    }

    let temporaryVectors: PlanVectors | undefined;
    try {
      let vectors: PlanVectors;
      if (!useCache) {
        temporaryVectors = createPlanVectors(plans);
        vectors = temporaryVectors;
      } else if (cachedPlan === plans && cachedVectors !== undefined) {
        vectors = cachedVectors;
      } else {
        vectors = createPlanVectors(plans);
        const previous = cachedVectors;
        cachedPlan = plans;
        cachedVectors = vectors;
        if (previous !== undefined) {
          deletePlanVectors(previous);
        }
      }

      const [vOff, vCnt, vItr, vSep] = vectors;
      const res = withInputBuffer(mod, imgArr, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.morphology_run(ptr, dt, sh, vOff, vCnt, vItr, vSep, opIdx, modeIdx, cval, outDtCode),
        ),
      );
      return writeOut(res, out);
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      if (useCache) {
        inUse = false;
      } else if (temporaryVectors !== undefined) {
        deletePlanVectors(temporaryVectors);
      }
    }
  }

  function runMorphologyWithOptions(
    opName: (typeof MORPHOLOGY_OPS)[number],
    image: ArrayLikeInput,
    footprint: FootprintInput,
    out: NDArray | null,
    modeOrOpts: string | { mode?: string; cval?: number },
    defaultMode: 'reflect' | 'ignore',
    cvalArg = 0.0,
  ): NDArray {
    const hasOptions = isOptionsObject(modeOrOpts);
    const mode = hasOptions ? (modeOrOpts.mode ?? defaultMode) : modeOrOpts;
    const cval = defaultMode === 'ignore' ? 0.0 : (hasOptions ? (modeOrOpts.cval ?? 0.0) : cvalArg);
    return runMorphology(opName, image, footprint, out, mode, cval);
  }

  function erosion(
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    modeOrOpts: string | { mode?: string; cval?: number } = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    return runMorphologyWithOptions('erosion', image, footprint, out, modeOrOpts, 'reflect', cvalArg);
  }

  function dilation(
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    modeOrOpts: string | { mode?: string; cval?: number } = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    return runMorphologyWithOptions('dilation', image, footprint, out, modeOrOpts, 'reflect', cvalArg);
  }

  function opening(
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    modeOrOpts: string | { mode?: string; cval?: number } = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    return runMorphologyWithOptions('opening', image, footprint, out, modeOrOpts, 'reflect', cvalArg);
  }

  function closing(
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    modeOrOpts: string | { mode?: string; cval?: number } = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    return runMorphologyWithOptions('closing', image, footprint, out, modeOrOpts, 'reflect', cvalArg);
  }

  function white_tophat(
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    modeOrOpts: string | { mode?: string; cval?: number } = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    return runMorphologyWithOptions('white_tophat', image, footprint, out, modeOrOpts, 'reflect', cvalArg);
  }

  function black_tophat(
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    modeOrOpts: string | { mode?: string; cval?: number } = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    return runMorphologyWithOptions('black_tophat', image, footprint, out, modeOrOpts, 'reflect', cvalArg);
  }

  function binary_erosion(
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    modeOrOpts: string | { mode?: string } = 'ignore',
  ): NDArray {
    const mode = isOptionsObject(modeOrOpts) ? (modeOrOpts.mode ?? 'ignore') : modeOrOpts;
    const rawErosion = mod._slimcv_binary_erosion_2d_raw;
    if (
      typeof rawErosion === 'function' &&
      (mode === 'max' || mode === 'min' || mode === 'ignore')
    ) {
      const imgArr = asNDArray(image);
      const outDt: DTypeName = out ? out.dtype : 'bool';
      if (
        imgArr.ndim === 2 &&
        imgArr.shape[0] >= 3 &&
        imgArr.shape[1] >= 3 &&
        (imgArr.dtype === 'bool' || imgArr.dtype === 'uint8') &&
        (outDt === 'bool' || outDt === 'uint8')
      ) {
        const modeIdx = mode === 'max' ? 5 : mode === 'min' ? 6 : 7;
        if (footprint === null || footprint === undefined) {
          const res = callRawArrayOp(mod, imgArr, outDt, imgArr.shape, out, (inPtr, _inDt, outPtr) =>
            rawErosion.call(mod, inPtr, imgArr.shape[0], imgArr.shape[1], 0, 0, 0, modeIdx, outPtr),
          );
          if (res !== null) return res;
        } else if (!isFootprintSequence(footprint)) {
          const fpArr = asNDArray(footprint);
          if (
            fpArr.ndim === 2 &&
            fpArr.shape[0] > 0 &&
            fpArr.shape[1] > 0 &&
            fpArr.size <= 256 &&
            (fpArr.dtype === 'bool' || fpArr.dtype === 'uint8')
          ) {
            const res = callRawArrayOp(mod, imgArr, outDt, imgArr.shape, out, (inPtr, _inDt, outPtr, _outDt, metaPtr) => {
              const fpBytes = fpArr.data as Uint8Array;
              mod.HEAPU8.set(
                fpBytes.byteOffset === 0 && fpBytes.byteLength === fpBytes.buffer.byteLength
                  ? fpBytes
                  : new Uint8Array(fpBytes.buffer, fpBytes.byteOffset, fpBytes.byteLength),
                metaPtr,
              );
              return rawErosion.call(
                mod,
                inPtr,
                imgArr.shape[0],
                imgArr.shape[1],
                metaPtr,
                fpArr.shape[0],
                fpArr.shape[1],
                modeIdx,
                outPtr,
              );
            });
            if (res !== null) return res;
          }
        }
      }
    }
    return runMorphology('binary_erosion', image, footprint, out, mode, 0.0);
  }

  function binary_dilation(
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    modeOrOpts: string | { mode?: string } = 'ignore',
  ): NDArray {
    return runMorphologyWithOptions('binary_dilation', image, footprint, out, modeOrOpts, 'ignore');
  }

  function binary_opening(
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    modeOrOpts: string | { mode?: string } = 'ignore',
  ): NDArray {
    return runMorphologyWithOptions('binary_opening', image, footprint, out, modeOrOpts, 'ignore');
  }

  function binary_closing(
    image: ArrayLikeInput,
    footprint: FootprintInput = null,
    out: NDArray | null = null,
    modeOrOpts: string | { mode?: string } = 'ignore',
  ): NDArray {
    return runMorphologyWithOptions('binary_closing', image, footprint, out, modeOrOpts, 'ignore');
  }

  function denseFootprint(
    shape: number[],
    dtype: DTypeName,
    kind: number,
    costs: number[],
    limit: number,
  ): NDArray {
    const vShape = toVecDouble(mod, shape);
    const vCosts = toVecDouble(mod, costs);
    try {
      return readOutputArray(
        mod,
        mod.morphology_footprint_dense(vShape, dtypeToCode(dtype), kind, vCosts, limit),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vShape.delete();
      vCosts.delete();
    }
  }

  function footprintElement(
    dtype: DTypeName,
    kind: number,
    dimensions: number,
    axis = 0,
    direction = 0,
    vertical = 0,
    horizontal = 0,
  ): NDArray {
    try {
      return readOutputArray(
        mod,
        mod.morphology_footprint_element(dtypeToCode(dtype), kind, dimensions, axis, direction, vertical, horizontal),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function readCrossDecomposition(
    values: number[],
    encode: (input: ReturnType<typeof toVecDouble>) => { size(): number; get(index: number): number; delete(): void },
  ): Array<[NDArray, number]> {
    const input = toVecDouble(mod, values);
    let flat: ReturnType<typeof encode> | undefined;
    try {
      flat = encode(input);
      const seq: Array<[NDArray, number]> = [];
      for (let i = 0; i < flat.size(); i += 3) {
        const vertical = flat.get(i);
        const horizontal = flat.get(i + 1);
        const repetitions = flat.get(i + 2);
        seq.push([footprintElement('uint8', 2, 2, 0, 0, vertical, horizontal), repetitions]);
      }
      return seq;
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      if (flat) flat.delete();
      input.delete();
    }
  }

  function sphereDecomposition(radius: number, dimensions: number, dtype: DTypeName): Array<[NDArray, number]> {
    if (radius === 1) {
      const fp = dimensions === 2
        ? disk(1, dtype, false, null) as NDArray
        : ball(1, dtype, false, null) as NDArray;
      return [[fp, 1]];
    }
    const maxR = dimensions === 2 ? 251 : 101;
    if (radius > maxR) {
      throw new Error(`precomputed ${dimensions}D decomposition unavailable for radius > ${maxR}`);
    }
    const vCounts = mod.morphology_footprint_sphere_counts(dimensions, radius);
    let t = 0, diam = 0, sq = 0;
    try {
      t = vCounts.get(0);
      diam = vCounts.get(1);
      sq = vCounts.get(2);
    } finally {
      vCounts.delete();
    }
    const seq: Array<[NDArray, number]> = [];
    if (t > 0) {
      if (dimensions === 2) {
        const first = footprintElement(dtype, 0, 2, 0, 0);
        const rot90 = (a: NDArray, k: number): NDArray => {
          let cur = a;
          for (let r = 0; r < (k % 4); ++r) {
            const [h, w] = cur.shape;
            const buf = allocTypedArray(cur.dtype, h * w);
            for (let row = 0; row < h; ++row) {
              for (let col = 0; col < w; ++col) {
                (buf as any)[(w - 1 - col) * h + row] = (cur.data as any)[row * w + col];
              }
            }
            cur = new NDArray(buf, [w, h], cur.dtype);
          }
          return cur;
        };
        seq.push([first, t], [rot90(first, 1), t], [rot90(first, 2), t], [rot90(first, 3), t]);
      } else {
        for (let axis = 0; axis < dimensions; ++axis) {
          for (const dir of [0, 2]) {
            seq.push([footprintElement(dtype, 0, dimensions, axis, dir), t]);
          }
        }
      }
    }
    if (diam > 0) {
      seq.push([footprintElement(dtype, 1, dimensions), diam]);
    }
    if (sq > 0) {
      seq.push([footprint_rectangle(new Array(dimensions).fill(3), dtype) as NDArray, sq]);
    }
    return seq;
  }

  function footprint_rectangle(
    shape: number[],
    dtypeOrOpts: DTypeName | { dtype?: DTypeName; decomposition?: string | null } = 'uint8',
    decompositionArg: string | null = null,
  ): NDArray | Array<[NDArray, number]> {
    const hasOptions = isOptionsObject(dtypeOrOpts);
    const dtype: DTypeName = hasOptions ? (dtypeOrOpts.dtype ?? 'uint8') : dtypeOrOpts;
    let decomposition = hasOptions ? decodeDecomposition(dtypeOrOpts) : decompositionArg;
    const hasEven = shape.some((w) => w % 2 === 0);
    if (decomposition === 'sequence' && hasEven) {
      decomposition = 'separable';
    }
    const partial = (dim: number, width: number): [NDArray, number] => {
      const target = shape.map((_, i) => (i === dim ? width : 1));
      return [denseFootprint(target, dtype, 0, [], 0.0), 1];
    };
    if (decomposition === null) {
      return denseFootprint(shape, dtype, 0, [], 0.0);
    }
    if (decomposition === 'separable') {
      return shape.map((w, dim) => partial(dim, w));
    }
    if (decomposition === 'sequence') {
      const minimum = Math.min(...shape);
      const reps = 1 + Math.floor((minimum - 3) / 2);
      const seq: Array<[NDArray, number]> = [
        [denseFootprint(new Array(shape.length).fill(3), dtype, 0, [], 0.0), reps],
      ];
      for (let dim = 0; dim < shape.length; ++dim) {
        if (shape[dim] > minimum) {
          seq.push(partial(dim, shape[dim] - minimum + 1));
        }
      }
      return seq;
    }
    throw new Error(`Unrecognized decomposition: ${decomposition}`);
  }

  function diamond(
    radius: number,
    dtype: DTypeName = 'uint8',
    decompositionOrOpts: string | null | { decomposition?: string | null } = null,
  ): NDArray | Array<[NDArray, number]> {
    const decomposition = decodeDecomposition(decompositionOrOpts);
    if (decomposition === null) {
      const n = 2 * radius + 1;
      const costs = Array.from({ length: n }, (_, i) => Math.abs(i - radius));
      return denseFootprint([n, n], dtype, 1, costs, radius);
    }
    if (decomposition === 'sequence') {
      const fp = diamond(1, dtype, null) as NDArray;
      return [[fp, 1 + Math.floor((2 * radius + 1 - fp.shape[0]) / 2)]];
    }
    throw new Error(`Unrecognized decomposition: ${decomposition}`);
  }

  function disk(
    radius: number,
    dtype: DTypeName = 'uint8',
    strictOrOpts: boolean | { strict_radius?: boolean; decomposition?: string | null } = true,
    decompositionArg: string | null = null,
  ): NDArray | Array<[NDArray, number]> {
    const { strict_radius, decomposition } = decodeRadiusOptions(strictOrOpts, decompositionArg);
    if (decomposition === null) {
      const rInt = Math.floor(radius);
      const coords: number[] = [];
      for (let i = -rInt; i <= rInt; ++i) coords.push(i);
      const lim = strict_radius ? radius : radius + 0.5;
      return denseFootprint([coords.length, coords.length], dtype, 2, coords.map((v) => v * v), lim * lim);
    }
    if (decomposition === 'sequence') {
      return sphereDecomposition(radius, 2, dtype);
    }
    if (decomposition === 'crosses') {
      const rInt = Math.floor(radius);
      const costs: number[] = [];
      for (let i = -rInt; i <= rInt; ++i) costs.push(i * i);
      const lim = strict_radius ? radius : radius + 0.5;
      return readCrossDecomposition(costs, (input) => mod.morphology_footprint_cross_costs(input, lim * lim));
    }
    throw new Error(`Unrecognized decomposition: ${decomposition}`);
  }

  function ball(
    radius: number,
    dtype: DTypeName = 'uint8',
    strictOrOpts: boolean | { strict_radius?: boolean; decomposition?: string | null } = true,
    decompositionArg: string | null = null,
  ): NDArray | Array<[NDArray, number]> {
    const { strict_radius, decomposition } = decodeRadiusOptions(strictOrOpts, decompositionArg);
    if (decomposition === null) {
      const n = Math.max(0, Math.floor(2 * radius + 1));
      const coords = n <= 1
        ? (n === 1 ? [-radius] : [])
        : Array.from({ length: n }, (_, i) => -radius + (2 * radius * i) / (n - 1));
      const lim = strict_radius ? radius : radius + 0.5;
      return denseFootprint([n, n, n], dtype, 3, coords.map((v) => v * v), lim * lim);
    }
    if (decomposition === 'sequence') {
      return sphereDecomposition(radius, 3, dtype);
    }
    throw new Error(`Unrecognized decomposition: ${decomposition}`);
  }

  function ellipse(
    width: number,
    height: number,
    dtype: DTypeName = 'uint8',
    decompositionOrOpts: string | null | { decomposition?: string | null } = null,
  ): NDArray | Array<[NDArray, number]> {
    const decomposition = decodeDecomposition(decompositionOrOpts);
    if (decomposition === null) {
      try {
        return readOutputArray(mod, mod.morphology_footprint_ellipse(width, height, dtypeToCode(dtype)));
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }
    if (decomposition === 'crosses') {
      const fp = ellipse(width, height, dtype, null) as NDArray;
      const [h, w] = fp.shape;
      const rStart = Math.floor(h / 2);
      const cStart = Math.floor(w / 2);
      const qRows = h - rStart;
      const qCols = w - cStart;
      const colSums = new Array<number>(qCols + 1).fill(0);
      for (let c = 0; c < qCols; ++c) {
        let sum = 0;
        for (let r = 0; r < qRows; ++r) {
          sum += Number((fp.data as any)[(rStart + r) * w + (cStart + c)]) ? 1 : 0;
        }
        colSums[c] = sum;
      }
      return readCrossDecomposition(colSums, (input) => mod.morphology_footprint_cross_sums(input, qRows));
    }
    throw new Error(`Unrecognized decomposition: ${decomposition}`);
  }

  function octahedron(
    radius: number,
    dtype: DTypeName = 'uint8',
    decompositionOrOpts: string | null | { decomposition?: string | null } = null,
  ): NDArray | Array<[NDArray, number]> {
    const decomposition = decodeDecomposition(decompositionOrOpts);
    if (decomposition === null) {
      try {
        return readOutputArray(
          mod,
          mod.morphology_footprint_octahedron(radius, dtypeToCode(dtype), Number.isInteger(radius)),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }
    if (decomposition === 'sequence') {
      const fp = octahedron(1, dtype, null) as NDArray;
      const nreps = 1 + Math.floor((2 * radius + 1 - 3) / 2);
      return [[fp, nreps]];
    }
    throw new Error(`Unrecognized decomposition: ${decomposition}`);
  }

  function octagon(
    m: number,
    n: number,
    dtype: DTypeName = 'uint8',
    decompositionOrOpts: string | null | { decomposition?: string | null } = null,
  ): NDArray | Array<[NDArray, number]> {
    const decomposition = decodeDecomposition(decompositionOrOpts);
    if (m === 0 && n === 0) {
      throw new Error('m and n cannot both be zero');
    }
    if (decomposition === null) {
      const size = m + 2 * n;
      const raw = NDArray.zeros([size, size], 'uint8');
      const d = raw.data as Uint8Array;
      d[0 * size + n] = 1;
      d[n * size + 0] = 1;
      d[0 * size + (m + n - 1)] = 1;
      d[(m + n - 1) * size + 0] = 1;
      d[(size - 1) * size + n] = 1;
      d[n * size + (size - 1)] = 1;
      d[(size - 1) * size + (m + n - 1)] = 1;
      d[(m + n - 1) * size + (size - 1)] = 1;
      try {
        const hull = withInputBuffer(mod, raw, (p, dt, sh) =>
          readOutputArray(mod, mod.morphology_footprint_hull(p, dt, sh)),
        );
        return hull.astype(dtype);
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }
    if (decomposition === 'sequence') {
      if (m <= 2 && n <= 2) {
        return [[octagon(m, n, dtype, null) as NDArray, 1]];
      }
      let mCur = m;
      let nCur = n;
      if (mCur === 0) {
        mCur = 2;
        nCur = n - 1;
      }
      const seq: Array<[NDArray, number]> = [];
      if (mCur > 1) {
        if (mCur % 2 === 0) {
          seq.push([NDArray.ones([mCur, 1], dtype), 1], [NDArray.ones([1, mCur], dtype), 1]);
        } else {
          seq.push([NDArray.ones([3, 3], dtype), 1 + Math.floor((mCur - 3) / 2)]);
        }
      }
      if (nCur > 0) {
        seq.push([footprintElement(dtype, 2, 2, 0, 0, 1, 1), nCur]);
      }
      return seq;
    }
    throw new Error(`Unrecognized decomposition: ${decomposition}`);
  }

  function star(a: number, dtype: DTypeName = 'uint8'): NDArray {
    if (a === 1) {
      return NDArray.ones([3, 3], dtype);
    }
    const m = 2 * a + 1;
    const n = Math.floor(a / 2);
    const dim = m + 2 * n;
    const c = Math.floor((dim - 1) / 2);
    const rotSq = NDArray.zeros([dim, dim], 'uint8');
    const rd = rotSq.data as Uint8Array;
    rd[0 * dim + c] = 1;
    rd[(dim - 1) * dim + c] = 1;
    rd[c * dim + 0] = 1;
    rd[c * dim + (dim - 1)] = 1;
    let hull: NDArray;
    try {
      hull = withInputBuffer(mod, rotSq, (p, dt, sh) =>
        readOutputArray(mod, mod.morphology_footprint_hull(p, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
    const out = NDArray.zeros([dim, dim], 'uint8');
    const od = out.data as Uint8Array;
    const hd = hull.data as Uint8Array;
    for (let r = 0; r < dim; ++r) {
      for (let col = 0; col < dim; ++col) {
        const inSq = r >= n && r < m + n && col >= n && col < m + n;
        od[r * dim + col] = (inSq || hd[r * dim + col] !== 0) ? 1 : 0;
      }
    }
    return out.astype(dtype);
  }

  function mirror_footprint(footprint: FootprintInput): NDArray | Array<[NDArray, number]> {
    if (footprint === null || footprint === undefined) {
      throw new Error('footprint cannot be null');
    }
    if (isFootprintSequence(footprint)) {
      return footprint.map(([fp, count]) => [mirror_footprint(fp) as NDArray, count]);
    }
    const arr = asNDArray(footprint as ArrayLikeInput);
    const buf = allocTypedArray(arr.dtype, arr.size);
    const n = arr.size;
    for (let i = 0; i < n; ++i) {
      (buf as any)[i] = (arr.data as any)[n - 1 - i];
    }
    return new NDArray(buf, arr.shape, arr.dtype);
  }

  function pad_footprint(
    footprint: FootprintInput,
    padEndOrOpts: boolean | { pad_end?: boolean } = true,
  ): NDArray | Array<[NDArray, number]> {
    const pad_end = isOptionsObject(padEndOrOpts) ? (padEndOrOpts.pad_end ?? true) : padEndOrOpts;
    if (footprint === null || footprint === undefined) {
      throw new Error('footprint cannot be null');
    }
    if (isFootprintSequence(footprint)) {
      return footprint.map(([fp, count]) => [pad_footprint(fp, pad_end) as NDArray, count]);
    }
    try {
      return withInputBuffer(mod, footprint as ArrayLikeInput, (p, dt, sh) =>
        readOutputArray(mod, mod.morphology_footprint_pad(p, dt, sh, pad_end)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function footprint_from_sequence(footprints: FootprintItem[]): NDArray {
    if (!isFootprintSequence(footprints)) {
      throw new Error('expected a sequence of (footprint, iterations) tuples');
    }
    const prepared = footprints.map(([raw, reps]) => [asNDArray(raw), reps] as const);
    const ndim = prepared[0][0].ndim;
    const shape = new Array<number>(ndim);
    for (let d = 0; d < ndim; ++d) {
      const [fp0, n0] = prepared[0];
      let s = fp0.shape[d] + (n0 - 1) * (fp0.shape[d] - 1);
      for (let i = 1; i < prepared.length; ++i) {
        const [fpi, ni] = prepared[i];
        s += ni * (fpi.shape[d] - 1);
      }
      shape[d] = s;
    }
    const img = NDArray.zeros(shape, 'bool');
    let centerIdx = 0;
    for (let d = 0; d < ndim; ++d) {
      centerIdx += Math.floor(shape[d] / 2) * img.strides[d];
    }
    (img.data as Uint8Array)[centerIdx] = 1;

    const paddedSeq: FootprintItem[] = prepared.map(([fp, reps]) => [
      pad_footprint(fp, false) as NDArray,
      reps,
    ]);
    return runMorphology('dilation', img, paddedSeq, null, 'reflect', 0.0);
  }

  function runIsotropic(
    op: number,
    image: ArrayLikeInput,
    radius: number,
    out: NDArray | null = null,
    spacing: number | readonly number[] | null = null,
  ): NDArray {
    const imgArr = asNDArray(image);
    if (imgArr.shape.some(n => !Number.isInteger(n)) || imgArr.size * dtypeItemSize(imgArr.dtype) !== imgArr.data.byteLength) {
      throw new Error('image shape and dtype must match the input buffer');
    }
    const sp = spacing === null || typeof spacing === 'number'
      ? new Array<number>(imgArr.ndim).fill(spacing ?? 1)
      : spacing;
    if (sp.length !== imgArr.ndim) throw new Error('spacing length must match image rank');
    const vSp = toVecDouble(mod, sp);
    try {
      const res = withInputBuffer(mod, imgArr, (p, dt, sh) =>
        readOutputArray(mod, mod.morphology_isotropic(p, dt, sh, radius, vSp, op)),
      );
      return writeOut(res, out);
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vSp.delete();
    }
  }

  function isotropic_erosion(
    image: ArrayLikeInput,
    radius: number,
    out: NDArray | null = null,
    spacing: number | readonly number[] | null = null,
  ): NDArray {
    return runIsotropic(0, image, radius, out, spacing);
  }

  function isotropic_dilation(
    image: ArrayLikeInput,
    radius: number,
    out: NDArray | null = null,
    spacing: number | readonly number[] | null = null,
  ): NDArray {
    return runIsotropic(1, image, radius, out, spacing);
  }

  function isotropic_opening(
    image: ArrayLikeInput,
    radius: number,
    out: NDArray | null = null,
    spacing: number | readonly number[] | null = null,
  ): NDArray {
    return runIsotropic(2, image, radius, out, spacing);
  }

  function isotropic_closing(
    image: ArrayLikeInput,
    radius: number,
    out: NDArray | null = null,
    spacing: number | readonly number[] | null = null,
  ): NDArray {
    return runIsotropic(3, image, radius, out, spacing);
  }

  function resolveFloodFootprint(
    img: NDArray,
    seedPoint: number[] | number,
    footprint: ArrayLikeInput | null,
    connectivity: number | null,
    tolerance: number | null,
  ) {
    const seed = Array.isArray(seedPoint) ? seedPoint : [seedPoint];
    const fp = footprint !== null && footprint !== undefined
      ? asNDArray(footprint).astype('bool')
      : defaultConnectivityFootprint(img.ndim, connectivity);
    if (fp.ndim !== img.ndim) {
      throw new Error('number of dimensions in image and footprint do not match');
    }
    if (fp.shape.some((s) => s % 2 !== 1)) {
      throw new Error('footprint size must be odd along all dimensions');
    }
    let hasTol = false;
    let low = 0.0;
    let high = 0.0;
    if (tolerance !== null && tolerance !== undefined) {
      hasTol = true;
      const tol = Math.abs(tolerance);
      let flatIdx = 0;
      for (let d = 0; d < img.ndim; ++d) {
        const s = img.shape[d];
        const coord = ((seed[d] % s) + s) % s;
        flatIdx += coord * img.strides[d];
      }
      const seedVal = Number((img.data as any)[flatIdx]);
      low = seedVal - tol;
      high = seedVal + tol;
      if (img.dtype === 'uint8') {
        low = Math.max(0, low);
        high = Math.min(255, high);
      } else if (img.dtype === 'int8') {
        low = Math.max(-128, low);
        high = Math.min(127, high);
      } else if (img.dtype === 'uint16') {
        low = Math.max(0, low);
        high = Math.min(65535, high);
      } else if (img.dtype === 'int16') {
        low = Math.max(-32768, low);
        high = Math.min(32767, high);
      } else if (img.dtype === 'uint32') {
        low = Math.max(0, low);
        high = Math.min(4294967295, high);
      } else if (img.dtype === 'int32') {
        low = Math.max(-2147483648, low);
        high = Math.min(2147483647, high);
      } else if (img.dtype === 'bool') {
        low = Math.max(0, low);
        high = Math.min(1, high);
      }
    }
    return { seed, fp, hasTol, low, high };
  }

  function flood(
    image: ArrayLikeInput,
    seed_point: number[] | number,
    footprintOrOpts: ArrayLikeInput | null | {
      footprint?: ArrayLikeInput | null;
      connectivity?: number | null;
      tolerance?: number | null;
    } = null,
    connectivityArg: number | null = null,
    toleranceArg: number | null = null,
  ): NDArray {
    let footprint: ArrayLikeInput | null = null;
    let connectivity = connectivityArg;
    let tolerance = toleranceArg;
    if (isOptionsObject(footprintOrOpts)) {
      const opts = footprintOrOpts as {
        footprint?: ArrayLikeInput | null;
        connectivity?: number | null;
        tolerance?: number | null;
      };
      footprint = opts.footprint ?? null;
      connectivity = opts.connectivity ?? null;
      tolerance = opts.tolerance ?? null;
    } else {
      footprint = footprintOrOpts as ArrayLikeInput | null;
    }
    const imgArr = asNDArray(image);
    if (imgArr.shape.some((d) => d === 0)) {
      return NDArray.zeros(imgArr.shape, 'bool');
    }
    const { seed, fp, hasTol, low, high } = resolveFloodFootprint(
      imgArr,
      seed_point,
      footprint,
      connectivity,
      tolerance,
    );
    const vSeed = toVecDouble(mod, seed);
    try {
      return withInputBuffer(mod, imgArr, (ip, idt, ish) =>
        withInputBuffer(mod, fp, (fpPtr, fpDt, fpSh) =>
          readOutputArray(mod, mod.morphology_flood(ip, idt, ish, vSeed, fpPtr, fpDt, fpSh, hasTol, low, high)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vSeed.delete();
    }
  }

  function flood_fill(
    image: ArrayLikeInput,
    seed_point: number[] | number,
    new_value: number,
    footprintOrOpts: ArrayLikeInput | null | {
      footprint?: ArrayLikeInput | null;
      connectivity?: number | null;
      tolerance?: number | null;
      in_place?: boolean;
    } = null,
    connectivityArg: number | null = null,
    toleranceArg: number | null = null,
    inPlaceArg = false,
  ): NDArray {
    let footprint: ArrayLikeInput | null = null;
    let connectivity = connectivityArg;
    let tolerance = toleranceArg;
    let in_place = inPlaceArg;
    if (isOptionsObject(footprintOrOpts)) {
      const opts = footprintOrOpts as {
        footprint?: ArrayLikeInput | null;
        connectivity?: number | null;
        tolerance?: number | null;
        in_place?: boolean;
      };
      footprint = opts.footprint ?? null;
      connectivity = opts.connectivity ?? null;
      tolerance = opts.tolerance ?? null;
      in_place = opts.in_place ?? false;
    } else {
      footprint = footprintOrOpts as ArrayLikeInput | null;
    }
    const imgArr = asNDArray(image);
    if (imgArr.shape.some((d) => d === 0)) {
      return in_place ? imgArr : imgArr.copy();
    }
    const { seed, fp, hasTol, low, high } = resolveFloodFootprint(
      imgArr,
      seed_point,
      footprint,
      connectivity,
      tolerance,
    );
    const vSeed = toVecDouble(mod, seed);
    try {
      const res = withInputBuffer(mod, imgArr, (ip, idt, ish) =>
        withInputBuffer(mod, fp, (fpPtr, fpDt, fpSh) =>
          readOutputArray(
            mod,
            mod.morphology_flood_fill(ip, idt, ish, vSeed, new_value, fpPtr, fpDt, fpSh, hasTol, low, high),
          ),
        ),
      );
      if (in_place) {
        if (image instanceof NDArray) {
          (image.data as any).set(res.data);
          return image;
        }
        if (ArrayBuffer.isView(image)) {
          (image as any).set(res.data);
        }
      }
      return res;
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vSeed.delete();
    }
  }

  function reconstruction(
    seed: ArrayLikeInput,
    mask: ArrayLikeInput,
    method: 'dilation' | 'erosion' = 'dilation',
    footprint: ArrayLikeInput | null = null,
    offset: number[] | null = null,
  ): NDArray {
    if (method !== 'dilation' && method !== 'erosion') {
      throw new Error(`Reconstruction method can be one of 'erosion' or 'dilation'. Got '${String(method)}'.`);
    }
    const seedArr = asNDArray(seed);
    const maskArr = asNDArray(mask);
    const fp = footprint !== null && footprint !== undefined
      ? asNDArray(footprint).astype('bool')
      : NDArray.ones(new Array(seedArr.ndim).fill(3), 'bool');
    let off: number[];
    if (offset === null || offset === undefined) {
      if (fp.shape.some((d) => d % 2 !== 1)) {
        throw new Error('Footprint dimensions must all be odd');
      }
      off = fp.shape.map((d) => Math.floor(d / 2));
    } else {
      if (offset.length !== fp.ndim) {
        throw new Error('Offset and footprint ndims must be equal.');
      }
      off = offset;
    }
    const vOff = toVecDouble(mod, off);
    try {
      return withInputBuffer(mod, seedArr, (sp, sdt, ssh) =>
        withInputBuffer(mod, maskArr, (mp, mdt, msh) =>
          withInputBuffer(mod, fp, (fpPtr, fpDt, fpSh) =>
            readOutputArray(
              mod,
              mod.morphology_reconstruction(
                sp, sdt, ssh,
                mp, mdt, msh,
                method === 'dilation' ? 0 : 1,
                fpPtr, fpDt, fpSh,
                vOff,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vOff.delete();
    }
  }

  function hExtrema(
    image: ArrayLikeInput,
    h: number,
    footprint: ArrayLikeInput | null,
    minima: boolean,
  ): NDArray {
    const imgArr = asNDArray(image);
    const fp = footprint !== null && footprint !== undefined
      ? asNDArray(footprint).astype('bool')
      : NDArray.ones(new Array(imgArr.ndim).fill(3), 'bool');
    try {
      return withInputBuffer(mod, imgArr, (ip, idt, ish) =>
        withInputBuffer(mod, fp, (fpPtr, fpDt, fpSh) =>
          readOutputArray(mod, mod.morphology_h_extrema(ip, idt, ish, h, fpPtr, fpDt, fpSh, minima)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function h_maxima(image: ArrayLikeInput, h: number, footprint: ArrayLikeInput | null = null): NDArray {
    return hExtrema(image, h, footprint, false);
  }

  function h_minima(image: ArrayLikeInput, h: number, footprint: ArrayLikeInput | null = null): NDArray {
    return hExtrema(image, h, footprint, true);
  }

  function localExtrema(
    image: ArrayLikeInput,
    minima: boolean,
    footprint: ArrayLikeInput | null = null,
    connectivity: number | null = null,
    indices = false,
    allow_borders = true,
  ): NDArray | NDArray[] {
    const imgArr = asNDArray(image);
    const hasFp = footprint !== null && footprint !== undefined;
    const conn = connectivity === null || connectivity === undefined ? 0 : connectivity;
    try {
      const mask = withInputBuffer(mod, imgArr, (ip, idt, ish) =>
        withOptionalInputBuffer(mod, hasFp ? footprint : null, (fpPtr, fpDt, fpSh) =>
          readOutputArray(
            mod,
            mod.morphology_local_extrema(ip, idt, ish, minima, fpPtr, fpDt, fpSh, hasFp, conn, allow_borders),
          ),
        ),
      );
      if (!indices) {
        return mask;
      }
      const ndim = mask.ndim;
      const strides = mask.strides;
      const data = mask.data as Uint8Array;
      let count = 0;
      for (let i = 0; i < data.length; ++i) {
        if (data[i]) ++count;
      }
      const cols = Array.from({ length: ndim }, () => new Int32Array(count));
      let k = 0;
      for (let i = 0; i < data.length; ++i) {
        if (!data[i]) continue;
        let rem = i;
        for (let d = 0; d < ndim; ++d) {
          const coord = Math.floor(rem / strides[d]);
          rem -= coord * strides[d];
          cols[d][k] = coord;
        }
        ++k;
      }
      return cols.map((c) => new NDArray(c, [count], 'int32'));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function local_maxima(
    image: ArrayLikeInput,
    footprint: ArrayLikeInput | null = null,
    connectivity: number | null = null,
    indices = false,
    allow_borders = true,
  ): NDArray | NDArray[] {
    return localExtrema(image, false, footprint, connectivity, indices, allow_borders);
  }

  function local_minima(
    image: ArrayLikeInput,
    footprint: ArrayLikeInput | null = null,
    connectivity: number | null = null,
    indices = false,
    allow_borders = true,
  ): NDArray | NDArray[] {
    return localExtrema(image, true, footprint, connectivity, indices, allow_borders);
  }

  function runMaxTree(
    image: ArrayLikeInput,
    operation: number,
    threshold: number,
    connectivity: number,
    parent: ArrayLikeInput | null,
    tree_traverser: ArrayLikeInput | null,
  ): NDArray[] {
    const hasTree = parent !== null && parent !== undefined && tree_traverser !== null && tree_traverser !== undefined;
    if (!hasTree && !Number.isSafeInteger(connectivity)) {
      throw new TypeError('max_tree connectivity must be an integer');
    }
    try {
      return withInputBuffer(mod, image, (ip, idt, ish, arr) =>
        withOptionalInputBuffer(mod, hasTree ? parent : null, (pp, pdt, psh) =>
          withOptionalInputBuffer(mod, hasTree ? tree_traverser : null, (tp, tdt, tsh) =>
            readOutputArrayList(
              mod,
              mod.morphology_max_tree(ip, idt, ish, operation, threshold,
                hasTree ? 1 : Math.min(arr.ndim, Math.max(1, connectivity)), pp, pdt, psh, tp, tdt, tsh),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function max_tree(image: ArrayLikeInput, connectivity = 1): [NDArray, NDArray] {
    const out = runMaxTree(image, 0, 0.0, connectivity, null, null);
    return [out[0], out[1]];
  }

  function max_tree_local_maxima(
    image: ArrayLikeInput,
    connectivity = 1,
    parent: ArrayLikeInput | null = null,
    tree_traverser: ArrayLikeInput | null = null,
  ): NDArray {
    return runMaxTree(image, 1, 0.0, connectivity, parent, tree_traverser)[0];
  }

  function area_opening(
    image: ArrayLikeInput,
    area_threshold = 64,
    connectivity = 1,
    parent: ArrayLikeInput | null = null,
    tree_traverser: ArrayLikeInput | null = null,
  ): NDArray {
    return runMaxTree(image, 2, area_threshold, connectivity, parent, tree_traverser)[0];
  }

  function area_closing(
    image: ArrayLikeInput,
    area_threshold = 64,
    connectivity = 1,
    parent: ArrayLikeInput | null = null,
    tree_traverser: ArrayLikeInput | null = null,
  ): NDArray {
    return runMaxTree(image, 3, area_threshold, connectivity, parent, tree_traverser)[0];
  }

  function diameter_opening(
    image: ArrayLikeInput,
    diameter_threshold = 8,
    connectivity = 1,
    parent: ArrayLikeInput | null = null,
    tree_traverser: ArrayLikeInput | null = null,
  ): NDArray {
    return runMaxTree(image, 4, diameter_threshold, connectivity, parent, tree_traverser)[0];
  }

  function diameter_closing(
    image: ArrayLikeInput,
    diameter_threshold = 8,
    connectivity = 1,
    parent: ArrayLikeInput | null = null,
    tree_traverser: ArrayLikeInput | null = null,
  ): NDArray {
    return runMaxTree(image, 5, diameter_threshold, connectivity, parent, tree_traverser)[0];
  }

  function medial_axis(
    image: ArrayLikeInput,
    mask: ArrayLikeInput | null = null,
    return_distance = false,
    rngOrOpts: number | null | { rng?: number | null } = null,
  ): NDArray | [NDArray, NDArray] {
    const rng = isOptionsObject(rngOrOpts) ? (rngOrOpts.rng ?? null) : rngOrOpts;
    const hasSeed = typeof rng === 'number';
    const seed = hasSeed ? rng : 0;
    try {
      const out = withInputBuffer(mod, image, (ip, idt, ish) =>
        withOptionalInputBuffer(mod, mask, (mp, mdt, msh) =>
          readOutputArrayList(
            mod,
            mod.morphology_medial_axis(ip, idt, ish, mp, mdt, msh, return_distance, hasSeed, seed),
          ),
        ),
      );
      return return_distance ? [out[0], out[1]] : out[0];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function skeletonize(
    image: ArrayLikeInput,
    methodOrOpts: string | null | { method?: string | null } = null,
  ): NDArray {
    const method = isOptionsObject(methodOrOpts) ? (methodOrOpts.method ?? null) : methodOrOpts;
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) =>
        readOutputArray(mod, mod.morphology_skeletonize(ip, idt, ish, method ?? '')),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function thin(image: ArrayLikeInput, max_num_iter: number | null = null): NDArray {
    const maxIter = max_num_iter === null || max_num_iter === undefined ? -1 : max_num_iter;
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) =>
        readOutputArray(mod, mod.morphology_thin(ip, idt, ish, maxIter)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function convex_hull_image(
    image: ArrayLikeInput,
    offset_coordinates = true,
    tolerance = 1e-10,
    include_borders = true,
  ): NDArray {
    if (tolerance !== 1e-10) {
      // tolerance is passed through for signature compatibility
    }
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) =>
        readOutputArray(
          mod,
          mod.morphology_convex_hull_image(ip, idt, ish, offset_coordinates, include_borders),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function convex_hull_object(
    image: ArrayLikeInput,
    connectivityOrOpts: number | { connectivity?: number } = 2,
  ): NDArray {
    const connectivity = isOptionsObject(connectivityOrOpts)
      ? (connectivityOrOpts.connectivity ?? 2)
      : connectivityOrOpts;
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) =>
        readOutputArray(mod, mod.morphology_convex_hull_object(ip, idt, ish, connectivity)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function label(
    label_image: ArrayLikeInput,
    background: number | null = null,
    return_num = false,
    connectivity: number | null = null,
  ): NDArray | [NDArray, number] {
    const image = asNDArray(label_image);
    const conn = connectivity ?? image.ndim;
    if (!Number.isInteger(conn) || conn < 1 || conn > image.ndim) {
      throw new RangeError('Connectivity must be between 1 and image.ndim');
    }
    const hasBg = background !== null && background !== undefined;
    const bgVal = hasBg ? (background as number) : 0;
    try {
      const res = withInputBuffer(mod, image, (ip, idt, ish) =>
        mod.morphology_label(ip, idt, ish, hasBg, bgVal, conn),
      );
      let arr: NDArray;
      let count: number;
      try {
        count = res.count;
        arr = readOutputArray(mod, res.labels);
      } finally {
        if (typeof res.delete === 'function') res.delete();
      }
      return return_num ? [arr, count] : arr;
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function remove_small_objects(
    ar: ArrayLikeInput,
    min_size: number | typeof DEPRECATED | { max_size?: number; connectivity?: number; out?: NDArray | null } = DEPRECATED,
    connectivityArg = 1,
    max_sizeArg = 64,
    outArg: NDArray | null = null,
  ): NDArray {
    let max_size = max_sizeArg;
    let connectivity = connectivityArg;
    let out = outArg;
    if (isOptionsObject(min_size)) {
      max_size = min_size.max_size ?? max_sizeArg;
      connectivity = min_size.connectivity ?? connectivityArg;
      out = min_size.out ?? outArg;
    } else if (min_size !== DEPRECATED) {
      max_size = min_size;
    }
    try {
      const res = withInputBuffer(mod, ar, (ip, idt, ish) =>
        readOutputArray(mod, mod.morphology_remove_small_objects(ip, idt, ish, max_size, connectivity)),
      );
      return writeOut(res, out);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function remove_small_holes(
    ar: ArrayLikeInput,
    area_threshold: number | typeof DEPRECATED | { max_size?: number; connectivity?: number; out?: NDArray | null } = DEPRECATED,
    connectivityArg = 1,
    max_sizeArg = 64,
    outArg: NDArray | null = null,
  ): NDArray {
    let max_size = max_sizeArg;
    let connectivity = connectivityArg;
    let out = outArg;
    if (isOptionsObject(area_threshold)) {
      max_size = area_threshold.max_size ?? max_sizeArg;
      connectivity = area_threshold.connectivity ?? connectivityArg;
      out = area_threshold.out ?? outArg;
    } else if (area_threshold !== DEPRECATED) {
      max_size = area_threshold;
    }
    if (out !== null && out !== undefined && out.dtype !== 'bool') {
      throw new Error('out dtype must be bool');
    }
    try {
      const res = withInputBuffer(mod, ar, (ip, idt, ish) =>
        readOutputArray(mod, mod.morphology_remove_small_holes(ip, idt, ish, max_size, connectivity)),
      );
      return writeOut(res, out);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function remove_objects_by_distance(
    label_image: ArrayLikeInput,
    min_distance: number,
    priorityOrOpts: ArrayLikeInput | null | {
      priority?: ArrayLikeInput | null;
      p_norm?: number;
      spacing?: number[] | null;
      out?: NDArray | null;
    } = null,
    pNormArg = 2,
    spacingArg: number[] | null = null,
    outArg: NDArray | null = null,
  ): NDArray {
    let priority: ArrayLikeInput | null = null;
    let p_norm = pNormArg;
    let spacing = spacingArg;
    let out = outArg;
    if (isOptionsObject(priorityOrOpts)) {
      const opts = priorityOrOpts as {
        priority?: ArrayLikeInput | null;
        p_norm?: number;
        spacing?: number[] | null;
        out?: NDArray | null;
      };
      priority = opts.priority ?? null;
      p_norm = opts.p_norm ?? pNormArg;
      spacing = opts.spacing ?? spacingArg;
      out = opts.out ?? outArg;
    } else {
      priority = priorityOrOpts as ArrayLikeInput | null;
    }
    const imgArr = asNDArray(label_image);
    if (imgArr.ndim < 1 || imgArr.ndim > 4) {
      throw new RangeError('remove_objects_by_distance supports 1D to 4D images');
    }
    if (spacing != null && spacing.length !== imgArr.ndim) {
      throw new RangeError('spacing length must match image rank');
    }
    const directOut = out?.dtype === imgArr.dtype ? out : undefined;
    const sp = spacing ?? new Array<number>(imgArr.ndim).fill(1.0);
    const vSp = toVecDouble(mod, sp);
    try {
      const res = withInputBuffer(mod, imgArr, (ip, idt, ish) =>
        withOptionalInputBuffer(mod, priority, (pp, pdt, psh) =>
          readOutputArray(
            mod,
            mod.morphology_remove_objects_by_distance(ip, idt, ish, min_distance, p_norm, vSp, pp, pdt, psh),
            directOut,
          ),
        ),
      );
      return directOut ? res : writeOut(res, out);
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vSp.delete();
    }
  }

  function distance_transform_edt(
    input: ArrayLikeInput,
    sampling: number | readonly number[] | null = null,
    return_distances = true,
    return_indices = false,
  ): NDArray | [NDArray, NDArray] {
    const arr = asNDArray(input);
    const sp = sampling === null ? [] : typeof sampling === 'number' ? new Array<number>(arr.ndim).fill(sampling) : [...sampling];
    const vSp = toVecDouble(mod, sp);
    try {
      const outs = withInputBuffer(mod, arr, (ip, idt, ish) =>
        readOutputArrayList(
          mod,
          mod.morphology_distance_transform_edt(ip, idt, ish, vSp, return_distances, return_indices),
        ),
      );
      if (return_distances && return_indices) {
        return [outs[0], outs[1]];
      }
      return outs[0];
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vSp.delete();
    }
  }

  function distance_transform_cdt(
    input: ArrayLikeInput,
    metric = 'cityblock',
    return_distances = true,
    return_indices = false,
  ): NDArray | [NDArray, NDArray] {
    const arr = asNDArray(input);
    try {
      const outs = withInputBuffer(mod, arr, (ip, idt, ish) =>
        readOutputArrayList(
          mod,
          mod.morphology_distance_transform_cdt(ip, idt, ish, metric, return_distances, return_indices),
        ),
      );
      if (return_distances && return_indices) {
        return [outs[0], outs[1]];
      }
      return outs[0];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function signed_distance_transform(
    input: ArrayLikeInput,
    sampling: number | readonly number[] | null = null,
  ): NDArray {
    const arr = asNDArray(input);
    const sp = sampling === null ? [] : typeof sampling === 'number' ? new Array<number>(arr.ndim).fill(sampling) : [...sampling];
    const vSp = toVecDouble(mod, sp);
    try {
      return withInputBuffer(mod, arr, (ip, idt, ish) => {
        const out = mod.morphology_signed_distance_transform(ip, idt, ish, vSp);
        try {
          return readOutputArray(mod, out);
        } finally {
          out.delete?.();
        }
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vSp.delete();
    }
  }

  function parabolic_erosion(
    image: ArrayLikeInput,
    scale = 1.0,
    sampling: number | readonly number[] | null = null,
  ): NDArray {
    const arr = asNDArray(image);
    const sp = sampling === null ? [] : typeof sampling === 'number' ? new Array<number>(arr.ndim).fill(sampling) : [...sampling];
    const vSp = toVecDouble(mod, sp);
    try {
      return withInputBuffer(mod, arr, (ip, idt, ish) => {
        const out = mod.morphology_parabolic_erosion(ip, idt, ish, scale, vSp);
        try {
          return readOutputArray(mod, out);
        } finally {
          out.delete?.();
        }
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vSp.delete();
    }
  }

  function parabolic_dilation(
    image: ArrayLikeInput,
    scale = 1.0,
    sampling: number | readonly number[] | null = null,
  ): NDArray {
    const arr = asNDArray(image);
    const sp = sampling === null ? [] : typeof sampling === 'number' ? new Array<number>(arr.ndim).fill(sampling) : [...sampling];
    const vSp = toVecDouble(mod, sp);
    try {
      return withInputBuffer(mod, arr, (ip, idt, ish) => {
        const out = mod.morphology_parabolic_dilation(ip, idt, ish, scale, vSp);
        try {
          return readOutputArray(mod, out);
        } finally {
          out.delete?.();
        }
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vSp.delete();
    }
  }

  function morphological_gradient(
    image: ArrayLikeInput,
    footprint: ArrayLikeInput | null = null,
    options: { mode?: string; cval?: number; out?: NDArray | null } = {},
  ): NDArray {
    const arr = asNDArray(image);
    const fpArr = footprint ? asNDArray(footprint) : null;
    try {
      const res = withInputBuffer(mod, arr, (ip, idt, ish) =>
        withOptionalInputBuffer(mod, fpArr, (fp, fdt, fsh) => {
          const out = mod.exposed_morphological_gradient(
            ip,
            idt,
            ish,
            fp,
            fdt,
            fsh,
            fpArr !== null,
            options.mode ?? 'reflect',
            options.cval ?? 0,
          );
          try {
            return readOutputArray(mod, out);
          } finally {
            out.delete?.();
          }
        }),
      );
      return options.out ? writeOut(res, options.out) : res;
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function binary_fill_holes(
    image: ArrayLikeInput,
    structure: ArrayLikeInput | null = null,
  ): NDArray {
    const arr = asNDArray(image);
    const stArr = structure ? asNDArray(structure) : null;
    try {
      return withInputBuffer(mod, arr, (ip, idt, ish) =>
        withOptionalInputBuffer(mod, stArr, (sp, sdt, ssh) => {
          const out = mod.exposed_binary_fill_holes(ip, idt, ish, sp, sdt, ssh, stArr !== null);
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

  function impose_minima(
    image: ArrayLikeInput,
    markers: ArrayLikeInput,
    footprint: ArrayLikeInput | null = null,
  ): NDArray {
    const arr = asNDArray(image);
    const mrkArr = asNDArray(markers);
    const fpArr = footprint ? asNDArray(footprint) : null;
    try {
      return withInputBuffer(mod, arr, (ip, idt, ish) =>
        withInputBuffer(mod, mrkArr, (mp, mdt, msh) =>
          withOptionalInputBuffer(mod, fpArr, (fp, fdt, fsh) => {
            const out = mod.exposed_impose_minima(ip, idt, ish, mp, mdt, msh, fp, fdt, fsh, fpArr !== null);
            try {
              return readOutputArray(mod, out);
            } finally {
              out.delete?.();
            }
          }),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function opening_by_reconstruction(
    image: ArrayLikeInput,
    footprint: ArrayLikeInput | null = null,
    options: { mode?: string; cval?: number; reconstruction_footprint?: ArrayLikeInput | null } = {},
  ): NDArray {
    const arr = asNDArray(image);
    const fpArr = footprint ? asNDArray(footprint) : null;
    const rfpArr = options.reconstruction_footprint ? asNDArray(options.reconstruction_footprint) : null;
    try {
      return withInputBuffer(mod, arr, (ip, idt, ish) =>
        withOptionalInputBuffer(mod, fpArr, (fp, fdt, fsh) =>
          withOptionalInputBuffer(mod, rfpArr, (rfp, rdt, rsh) => {
            const out = mod.exposed_opening_by_reconstruction(
              ip,
              idt,
              ish,
              fp,
              fdt,
              fsh,
              fpArr !== null,
              options.mode ?? 'reflect',
              options.cval ?? 0,
              rfp,
              rdt,
              rsh,
              rfpArr !== null,
            );
            try {
              return readOutputArray(mod, out);
            } finally {
              out.delete?.();
            }
          }),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function closing_by_reconstruction(
    image: ArrayLikeInput,
    footprint: ArrayLikeInput | null = null,
    options: { mode?: string; cval?: number; reconstruction_footprint?: ArrayLikeInput | null } = {},
  ): NDArray {
    const arr = asNDArray(image);
    const fpArr = footprint ? asNDArray(footprint) : null;
    const rfpArr = options.reconstruction_footprint ? asNDArray(options.reconstruction_footprint) : null;
    try {
      return withInputBuffer(mod, arr, (ip, idt, ish) =>
        withOptionalInputBuffer(mod, fpArr, (fp, fdt, fsh) =>
          withOptionalInputBuffer(mod, rfpArr, (rfp, rdt, rsh) => {
            const out = mod.exposed_closing_by_reconstruction(
              ip,
              idt,
              ish,
              fp,
              fdt,
              fsh,
              fpArr !== null,
              options.mode ?? 'reflect',
              options.cval ?? 0,
              rfp,
              rdt,
              rsh,
              rfpArr !== null,
            );
            try {
              return readOutputArray(mod, out);
            } finally {
              out.delete?.();
            }
          }),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function h_dome(
    image: ArrayLikeInput,
    h: number,
    footprint: ArrayLikeInput | null = null,
  ): NDArray {
    const arr = asNDArray(image);
    const fpArr = footprint ? asNDArray(footprint) : null;
    try {
      return withInputBuffer(mod, arr, (ip, idt, ish) =>
        withOptionalInputBuffer(mod, fpArr, (fp, fdt, fsh) => {
          const out = mod.exposed_h_dome(ip, idt, ish, h, fp, fdt, fsh, fpArr !== null);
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

  function unpackThreeWasmArrays(a: any, b: any, c: any): [NDArray, NDArray, NDArray] {
    let arrA: NDArray;
    let arrB: NDArray;
    try {
      arrA = readOutputArray(mod, a);
    } catch (err) {
      try { b?.delete?.(); } catch {}
      try { c?.delete?.(); } catch {}
      throw err;
    }
    try {
      arrB = readOutputArray(mod, b);
    } catch (err) {
      try { c?.delete?.(); } catch {}
      throw err;
    }
    const arrC = readOutputArray(mod, c);
    return [arrA, arrB, arrC];
  }

  function min_tree(
    image: ArrayLikeInput,
    connectivityOrOpts: number | MinTreeOptions = 1,
  ): [NDArray, NDArray] {
    const connectivity = isOptionsObject(connectivityOrOpts)
      ? (connectivityOrOpts.connectivity ?? 1)
      : connectivityOrOpts;
    if (!Number.isSafeInteger(connectivity)) {
      throw new TypeError('min_tree connectivity must be an integer');
    }
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) => {
        const box = mod.morphology_min_tree(ip, idt, ish, connectivity | 0);
        let parent: NDArray;
        try {
          parent = readOutputArray(mod, box.parent);
        } catch (err) {
          try { box.traverser?.delete?.(); } catch {}
          try { box.shape?.delete?.(); } catch {}
          throw err;
        }
        try {
          const traverser = readOutputArray(mod, box.traverser);
          return [parent, traverser] as [NDArray, NDArray];
        } finally {
          box.shape?.delete?.();
        }
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function tree_of_shapes(image: ArrayLikeInput): [NDArray, NDArray, [number, number]] {
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) => {
        const box = mod.morphology_tree_of_shapes(ip, idt, ish);
        const [parent, traverser, shapeArr] = unpackThreeWasmArrays(
          box.parent, box.traverser, box.shape,
        );
        const sData = shapeArr.data as any;
        return [parent, traverser, [Number(sData[0]), Number(sData[1])]];
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function alpha_tree(
    image: ArrayLikeInput,
    metricOrOpts: AlphaTreeMetric | AlphaTreeOptions = 'l1',
  ): [NDArray, NDArray, NDArray] {
    const metric = isOptionsObject(metricOrOpts)
      ? (metricOrOpts.metric ?? 'l1')
      : metricOrOpts;
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) => {
        const box = mod.morphology_alpha_tree(ip, idt, ish, metric);
        return unpackThreeWasmArrays(box.parent, box.alt, box.node_attr);
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function watershed_cuts(
    image: ArrayLikeInput,
    connectivityOrOpts: number | WatershedCutsOptions = 1,
  ): NDArray {
    const connectivity = isOptionsObject(connectivityOrOpts)
      ? (connectivityOrOpts.connectivity ?? 1)
      : connectivityOrOpts;
    if (!Number.isSafeInteger(connectivity)) {
      throw new TypeError('watershed_cuts connectivity must be an integer');
    }
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) =>
        readOutputArray(mod, mod.morphology_watershed_cuts(ip, idt, ish, connectivity | 0)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function extinction_values(
    image: ArrayLikeInput,
    attributeOrOpts: ExtinctionAttribute | ExtinctionValuesOptions = 'area',
    connectivityArg = 1,
    extremaOrOpts: ExtinctionExtrema | { extrema?: ExtinctionExtrema } = 'maxima',
  ): NDArray {
    let attribute: ExtinctionAttribute = 'area';
    let connectivity = connectivityArg;
    let extrema: ExtinctionExtrema = isOptionsObject(extremaOrOpts)
      ? (extremaOrOpts.extrema ?? 'maxima')
      : extremaOrOpts;
    if (isOptionsObject(attributeOrOpts)) {
      attribute = attributeOrOpts.attribute ?? 'area';
      connectivity = attributeOrOpts.connectivity ?? connectivityArg;
      extrema = attributeOrOpts.extrema ?? extrema;
    } else {
      attribute = attributeOrOpts;
    }
    if (!Number.isSafeInteger(connectivity)) {
      throw new TypeError('extinction_values connectivity must be an integer');
    }
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) =>
        readOutputArray(
          mod,
          mod.morphology_extinction_values(ip, idt, ish, attribute, connectivity | 0, extrema),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function decodeMorphologyArgs(
    modeOrOpts: string | ChordMorphologyOptions | NonflatMorphologyOptions,
    cvalArg: number,
  ): { mode: string; cval: number; out: NDArray | null } {
    if (isOptionsObject(modeOrOpts)) {
      return {
        mode: modeOrOpts.mode ?? 'reflect',
        cval: modeOrOpts.cval ?? cvalArg,
        out: modeOrOpts.out ?? null,
      };
    }
    return { mode: modeOrOpts, cval: cvalArg, out: null };
  }

  function runPairMorphology(
    fnName:
      | 'morphology_chord_erosion'
      | 'morphology_chord_dilation'
      | 'morphology_nonflat_erosion'
      | 'morphology_nonflat_dilation',
    image: ArrayLikeInput,
    element: ArrayLikeInput,
    modeOrOpts: string | ChordMorphologyOptions | NonflatMorphologyOptions = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    const { mode, cval, out } = decodeMorphologyArgs(modeOrOpts, cvalArg);
    try {
      const res = withInputBuffer(mod, image, (ip, idt, ish) =>
        withInputBuffer(mod, element, (ep, edt, esh) =>
          readOutputArray(mod, mod[fnName](ip, idt, ish, ep, edt, esh, mode, Number(cval))),
        ),
      );
      return writeOut(res, out);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function chord_erosion(
    image: ArrayLikeInput,
    footprint: ArrayLikeInput,
    modeOrOpts: string | ChordMorphologyOptions = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    return runPairMorphology('morphology_chord_erosion', image, footprint, modeOrOpts, cvalArg);
  }

  function chord_dilation(
    image: ArrayLikeInput,
    footprint: ArrayLikeInput,
    modeOrOpts: string | ChordMorphologyOptions = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    return runPairMorphology('morphology_chord_dilation', image, footprint, modeOrOpts, cvalArg);
  }

  function hit_or_miss(
    image: ArrayLikeInput,
    structure1: ArrayLikeInput,
    structure2: ArrayLikeInput | null | { structure2?: ArrayLikeInput | null } = null,
  ): NDArray {
    const s2: ArrayLikeInput | null = isOptionsObject(structure2)
      ? ((structure2 as { structure2?: ArrayLikeInput | null }).structure2 ?? null)
      : (structure2 as ArrayLikeInput | null);
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) =>
        withInputBuffer(mod, structure1, (s1p, s1dt, s1sh) =>
          withOptionalInputBuffer(mod, s2, (s2p, s2dt, s2sh, s2Arr) =>
            readOutputArray(
              mod,
              mod.morphology_hit_or_miss(ip, idt, ish, s1p, s1dt, s1sh, s2p, s2dt, s2sh, s2Arr !== null),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function nonflat_erosion(
    image: ArrayLikeInput,
    structuring_element: ArrayLikeInput,
    modeOrOpts: string | NonflatMorphologyOptions = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    return runPairMorphology('morphology_nonflat_erosion', image, structuring_element, modeOrOpts, cvalArg);
  }

  function nonflat_dilation(
    image: ArrayLikeInput,
    structuring_element: ArrayLikeInput,
    modeOrOpts: string | NonflatMorphologyOptions = 'reflect',
    cvalArg = 0.0,
  ): NDArray {
    return runPairMorphology('morphology_nonflat_dilation', image, structuring_element, modeOrOpts, cvalArg);
  }

  function medial_axis_3d(
    image: ArrayLikeInput,
    returnDistanceOrOpts: boolean | MedialAxis3DOptions = false,
  ): NDArray | [NDArray, NDArray] {
    const return_distance = isOptionsObject(returnDistanceOrOpts)
      ? Boolean(returnDistanceOrOpts.return_distance ?? false)
      : Boolean(returnDistanceOrOpts);
    try {
      return withInputBuffer(mod, image, (ip, idt, ish) => {
        const box = mod.morphology_medial_axis_3d(ip, idt, ish, return_distance);
        let skeleton: NDArray;
        try {
          skeleton = readOutputArray(mod, box.skeleton);
        } catch (err) {
          try { box.distance?.delete?.(); } catch {}
          throw err;
        }
        if (return_distance && box.has_distance) {
          const distance = readOutputArray(mod, box.distance);
          return [skeleton, distance];
        }
        try { box.distance?.delete?.(); } catch {}
        return skeleton;
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function prune_skeleton_spurs(
    skeleton: ArrayLikeInput,
    minLengthOrOpts: number | PruneSkeletonSpursOptions = 5,
    preserve_cycles_arg = true,
  ): NDArray {
    let min_length = 5;
    let preserve_cycles = preserve_cycles_arg;
    if (isOptionsObject(minLengthOrOpts)) {
      min_length = minLengthOrOpts.min_length ?? 5;
      preserve_cycles = minLengthOrOpts.preserve_cycles ?? preserve_cycles_arg;
    } else {
      min_length = minLengthOrOpts;
    }
    try {
      return withInputBuffer(mod, skeleton, (sp, sdt, ssh) =>
        readOutputArray(
          mod,
          mod.morphology_prune_skeleton_spurs(sp, sdt, ssh, Number(min_length), Boolean(preserve_cycles)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    alpha_tree,
    area_closing,
    area_opening,
    ball,
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    binary_opening,
    black_tophat,
    chord_dilation,
    chord_erosion,
    closing,
    closing_by_reconstruction,
    convex_hull_image,
    convex_hull_object,
    diameter_closing,
    diameter_opening,
    diamond,
    dilation,
    disk,
    distance_transform_cdt,
    distance_transform_edt,
    ellipse,
    erosion,
    extinction_values,
    flood,
    flood_fill,
    footprint_from_sequence,
    footprint_rectangle,
    h_dome,
    h_maxima,
    h_minima,
    hit_or_miss,
    impose_minima,
    isotropic_closing,
    isotropic_dilation,
    isotropic_erosion,
    isotropic_opening,
    label,
    local_maxima,
    local_minima,
    max_tree,
    max_tree_local_maxima,
    medial_axis,
    medial_axis_3d,
    min_tree,
    mirror_footprint,
    morphological_gradient,
    nonflat_dilation,
    nonflat_erosion,
    octagon,
    octahedron,
    opening,
    opening_by_reconstruction,
    pad_footprint,
    parabolic_dilation,
    parabolic_erosion,
    prune_skeleton_spurs,
    reconstruction,
    remove_objects_by_distance,
    remove_small_holes,
    remove_small_objects,
    signed_distance_transform,
    skeletonize,
    star,
    thin,
    tree_of_shapes,
    watershed_cuts,
    white_tophat,
  };
}
