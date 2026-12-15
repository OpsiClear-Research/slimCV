import {
  NDArray,
  allocTypedArray,
  asNDArray,
  callRawArrayOp,
  readOutputArray,
  readOutputArrayList,
  toVecDouble,
  translateWasmError,
  createWasmCaller,
  withInputBuffer,
  withOptionalInputBuffer,
} from '../ndarray.js';
import { isOptionsObject, mulberry32Float } from '../helpers.js';
import { AnyTypedArray, SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export type ContourMode = 'external' | 'list' | 'ccomp' | 'tree';
export type ContourMethod = 'none' | 'simple';

export interface FindContoursHierarchyOptions {
  mode?: ContourMode;
  method?: ContourMethod;
}

export interface PersistentHomologyOptions {
  max_dim?: number | null;
  persistence_threshold?: number;
}

export interface PersistentHomologyResult {
  pairs: NDArray;
  offsets: NDArray;
  diagrams: NDArray[];
  h0: NDArray;
  h1?: NDArray;
  h2?: NDArray;
  [key: string]: NDArray | NDArray[] | undefined;
}

export interface RadiomicsGlrlmOptions {
  mask?: ArrayInput | null;
  levels?: number;
  distances?: number | readonly number[];
}

export interface RadiomicsGlrlmResult {
  matrix: NDArray;
  sre: number;
  lre: number;
  gln: number;
  rln: number;
  rp: number;
}

export interface RadiomicsGlszmOptions {
  mask?: ArrayInput | null;
  levels?: number;
}

export interface RadiomicsGlszmResult {
  matrix: NDArray;
  sze: number;
  lze: number;
  gln: number;
  zsn: number;
  zp: number;
}

export interface RadiomicsNgtdmOptions {
  mask?: ArrayInput | null;
  levels?: number;
  distance?: number;
}

export interface RadiomicsNgtdmResult {
  s: NDArray;
  p: NDArray;
  coarseness: number;
  contrast: number;
  busyness: number;
  complexity: number;
  strength: number;
}

function makeSeededRng(rng?: number | (() => number) | null): () => number {
  if (typeof rng === 'function') return rng;
  const state = (typeof rng === 'number' ? (rng >>> 0) : (Date.now() >>> 0)) || 0x12345678;
  return mulberry32Float(state);
}

function readOwnedNumbers(vec: { size(): number; get(index: number): number; delete(): void }): number[] {
  const out: number[] = [];
  try {
    for (let i = 0; i < vec.size(); ++i) out.push(vec.get(i));
    return out;
  } finally {
    vec.delete();
  }
}

function sampleWithoutReplacement(n: number, k: number, rand: () => number): number[] {
  const pool = new Array<number>(n);
  for (let i = 0; i < n; ++i) pool[i] = i;
  const out = new Array<number>(k);
  for (let i = 0; i < k; ++i) {
    const j = i + Math.floor(rand() * (n - i));
    const tmp = pool[i];
    pool[i] = pool[j];
    pool[j] = tmp;
    out[i] = pool[i];
  }
  return out;
}

function normalizeSpacing(spacing: readonly number[] | null | undefined, ndim: number): number[] {
  if (spacing === null || spacing === undefined) {
    return new Array<number>(ndim).fill(1.0);
  }
  if (spacing.length !== ndim) {
    throw new Error(`spacing length (${spacing.length}) must match image ndim (${ndim})`);
  }
  return [...spacing];
}

function sliceNDArray(arr: NDArray, slices: Array<[number, number]>, mask: NDArray): NDArray {
  const spatialRank = slices.length;
  const channels = arr.shape[spatialRank] ?? 1;
  const outShape = arr.ndim === spatialRank ? mask.shape : [...mask.shape, channels];
  const out = NDArray.zeros(outShape, arr.dtype);
  const dst = out.data;
  const src = arr.data;
  const width = mask.shape[spatialRank - 1];
  let pixel = 0;
  const copyRow = (base: number) => {
    for (let x = 0; x < width; ++x, ++pixel, base += channels) {
      if (!mask.data[pixel]) continue;
      for (let k = 0; k < channels; ++k) dst[pixel * channels + k] = src[base + k];
    }
  };

  if (spatialRank === 2) {
    for (let r = slices[0][0]; r < slices[0][1]; ++r)
      copyRow((r * arr.shape[1] + slices[1][0]) * channels);
  } else if (spatialRank === 3) {
    for (let z = slices[0][0]; z < slices[0][1]; ++z)
      for (let r = slices[1][0]; r < slices[1][1]; ++r)
        copyRow(((z * arr.shape[1] + r) * arr.shape[2] + slices[2][0]) * channels);
  } else {
    const rows = mask.size / width;
    for (let row = 0; row < rows; ++row) {
      let base = slices[spatialRank - 1][0] * channels;
      let rem = row;
      for (let d = spatialRank - 2; d >= 0; --d) {
        base += (slices[d][0] + rem % mask.shape[d]) * arr.strides[d];
        rem = Math.floor(rem / mask.shape[d]);
      }
      copyRow(base);
    }
  }
  return out;
}

// Only the optional last intensity axis is a channel. The spatial axes of
// every input (including moment tensors) stay together in each projection.
function regionChannels<T extends number | ArrayInput>(
  input: NDArray, rank: number, apply: (plane: NDArray, channel: number) => T,
): T | NDArray {
  if (input.ndim === rank) return apply(input, 0);
  const channels = input.shape[rank];
  const shape = input.shape.slice(0, rank);
  const plane = channels === 1 ? input.reshape(...shape) : NDArray.zeros(shape, input.dtype);
  let result: NDArray | undefined;
  for (let c = 0; c < channels; ++c) {
    if (channels > 1) {
      const dst = plane.data;
      for (let i = 0; i < dst.length; ++i) dst[i] = input.data[i * channels + c];
    }
    const value = apply(plane, c);
    if (typeof value === 'number') {
      result ??= NDArray.zeros([channels], 'float64');
      if (result.ndim !== 1) throw new Error('Inconsistent extra property channel shapes');
      (result.data as Float64Array)[c] = value;
    } else {
      const part = asNDArray(value);
      result ??= NDArray.zeros([...part.shape, channels], part.dtype);
      const target = result;
      if (target.ndim !== part.ndim + 1 || part.shape.some((n, d) => target.shape[d] !== n))
        throw new Error('Inconsistent extra property channel shapes');
      const dst = target.data;
      for (let i = 0; i < part.data.length; ++i) dst[i * channels + c] = part.data[i];
    }
  }
  return result!;
}

function regionVector(value: unknown): value is ArrayLike<number> {
  return (Array.isArray(value) || ArrayBuffer.isView(value)) && 0 in value && typeof value[0] === 'number';
}

function lineHull(mask: NDArray): NDArray {
  const out = mask.copy();
  const data = out.data as Uint8Array;
  const first = data.indexOf(1);
  if (first >= 0) data.fill(1, first, data.lastIndexOf(1) + 1);
  return out;
}

function getNDIndex(arr: NDArray, coords: readonly number[]): number {
  let offset = 0;
  for (let d = 0; d < coords.length; ++d) {
    offset += coords[d] * arr.strides[d];
  }
  return Number((arr.data as any)[offset]);
}

function setNDIndex(arr: NDArray, coords: readonly number[], value: number): void {
  let offset = 0;
  for (let d = 0; d < coords.length; ++d) {
    offset += coords[d] * arr.strides[d];
  }
  (arr.data as any)[offset] = value;
}

function comb(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  const kk = Math.min(k, n - k);
  let res = 1;
  for (let i = 1; i <= kk; ++i) {
    res = (res * (n - kk + i)) / i;
  }
  return res;
}

function convexHull2D(points: Array<[number, number]>): Array<[number, number]> {
  if (points.length <= 2) return [...points];
  const sorted = [...points].sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const unique: Array<[number, number]> = [];
  for (const p of sorted) {
    if (unique.length === 0 || unique[unique.length - 1][0] !== p[0] || unique[unique.length - 1][1] !== p[1]) {
      unique.push(p);
    }
  }
  if (unique.length <= 2) return unique;
  const cross = (o: [number, number], a: [number, number], b: [number, number]) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: Array<[number, number]> = [];
  for (const p of unique) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: Array<[number, number]> = [];
  for (let i = unique.length - 1; i >= 0; --i) {
    const p = unique[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return [...lower, ...upper];
}

function binaryFillHoles2D(mask: NDArray): NDArray {
  const [h, w] = mask.shape;
  const out = new Uint8Array(h * w);
  const src = mask.data as Uint8Array;
  const visited = new Uint8Array((h + 2) * (w + 2));
  const pw = w + 2;
  const queue = new Int32Array((h + 2) * (w + 2));
  let head = 0;
  let tail = 0;
  visited[0] = 1;
  queue[tail++] = 0;
  const isBg = (r: number, c: number) => {
    if (r < 0 || r >= h || c < 0 || c >= w) return true;
    return src[r * w + c] === 0;
  };
  const dr = [-1, 1, 0, 0];
  const dc = [0, 0, -1, 1];
  while (head < tail) {
    const cur = queue[head++];
    const pr = Math.floor(cur / pw);
    const pc = cur % pw;
    for (let k = 0; k < 4; ++k) {
      const npr = pr + dr[k];
      const npc = pc + dc[k];
      if (npr < 0 || npr >= h + 2 || npc < 0 || npc >= pw) continue;
      const idx = npr * pw + npc;
      if (visited[idx]) continue;
      if (isBg(npr - 1, npc - 1)) {
        visited[idx] = 1;
        queue[tail++] = idx;
      }
    }
  }
  for (let r = 0; r < h; ++r) {
    for (let c = 0; c < w; ++c) {
      out[r * w + c] = visited[(r + 1) * pw + (c + 1)] ? 0 : 1;
    }
  }
  return new NDArray(out, [h, w], 'bool');
}

function binaryFillHoles3D(mask: NDArray): NDArray {
  const [d, h, w] = mask.shape;
  const out = new Uint8Array(d * h * w);
  const src = mask.data as Uint8Array;
  const pd = d + 2;
  const ph = h + 2;
  const pw = w + 2;
  const visited = new Uint8Array(pd * ph * pw);
  const queue = new Int32Array(pd * ph * pw);
  let head = 0;
  let tail = 0;
  visited[0] = 1;
  queue[tail++] = 0;
  const isBg = (z: number, r: number, c: number) => {
    if (z < 0 || z >= d || r < 0 || r >= h || c < 0 || c >= w) return true;
    return src[(z * h + r) * w + c] === 0;
  };
  const dz = [-1, 1, 0, 0, 0, 0];
  const dr = [0, 0, -1, 1, 0, 0];
  const dc = [0, 0, 0, 0, -1, 1];
  while (head < tail) {
    const cur = queue[head++];
    const pz = Math.floor(cur / (ph * pw));
    const rem = cur - pz * ph * pw;
    const pr = Math.floor(rem / pw);
    const pc = rem % pw;
    for (let k = 0; k < 6; ++k) {
      const npz = pz + dz[k];
      const npr = pr + dr[k];
      const npc = pc + dc[k];
      if (npz < 0 || npz >= pd || npr < 0 || npr >= ph || npc < 0 || npc >= pw) continue;
      const idx = (npz * ph + npr) * pw + npc;
      if (visited[idx]) continue;
      if (isBg(npz - 1, npr - 1, npc - 1)) {
        visited[idx] = 1;
        queue[tail++] = idx;
      }
    }
  }
  for (let z = 0; z < d; ++z) {
    for (let r = 0; r < h; ++r) {
      for (let c = 0; c < w; ++c) {
        out[(z * h + r) * w + c] = visited[((z + 1) * ph + (r + 1)) * pw + (c + 1)] ? 0 : 1;
      }
    }
  }
  return new NDArray(out, [d, h, w], 'bool');
}

const regionStateRegistry = typeof FinalizationRegistry !== 'undefined'
  ? new FinalizationRegistry((handle: any) => {
    try {
      handle?.delete?.();
    } catch {
      // ignore cleanup errors
    }
  })
  : null;

export function createMeasureModule(mod: SlimCVWasmModule) {
  const callWasm = createWasmCaller(mod);

  class RansacModelProtocol {
    static from_estimate(_data: any): RansacModelProtocol {
      throw new Error('RansacModelProtocol.from_estimate must be implemented');
    }
    estimate(_data: any): boolean {
      throw new Error('RansacModelProtocol.estimate must be implemented');
    }
    residuals(_data: any): NDArray {
      throw new Error('RansacModelProtocol.residuals must be implemented');
    }
  }

  class CircleModel extends RansacModelProtocol {
    center: NDArray;
    radius: number;

    constructor(center: ArrayInput = [0, 0], radius = 1) {
      super();
      this.center = asNDArray(center, [2], 'float64');
      this.radius = Number(radius);
    }

    get params(): [NDArray, number] {
      return [this.center, this.radius];
    }

    static from_estimate(data: ArrayInput): CircleModel {
      const m = new CircleModel();
      if (!m.estimate(data)) {
        throw new Error('CircleModel: estimation failed');
      }
      return m;
    }

    estimate(data: ArrayInput): boolean {
      return callWasm(() =>
        withInputBuffer(mod, data, (ptr, dt, sh) => {
          const res = mod.measure_fit_circle(ptr, dt, sh);
          if (!res.ok) return false;
          this.center = new NDArray(new Float64Array([res.cx, res.cy]), [2], 'float64');
          this.radius = res.radius;
          return true;
        })
      );
    }

    residuals(data: ArrayInput): NDArray {
      const cx = Number(this.center.data[0]);
      const cy = Number(this.center.data[1]);
      return callWasm(() =>
        withInputBuffer(mod, data, (ptr, dt, sh) =>
          readOutputArray(mod, mod.measure_circle_residuals(ptr, dt, sh, cx, cy, this.radius))
        )
      );
    }

    predict_xy(t: ArrayInput, params?: [ArrayInput, number]): NDArray {
      const c = params ? asNDArray(params[0], [2], 'float64') : this.center;
      const r = params ? Number(params[1]) : this.radius;
      const cx = Number(c.data[0]);
      const cy = Number(c.data[1]);
      return callWasm(() =>
        withInputBuffer(mod, t, (ptr, dt, sh) =>
          readOutputArray(mod, mod.measure_predict_circle(ptr, dt, sh, cx, cy, r))
        )
      );
    }
  }

  class EllipseModel extends RansacModelProtocol {
    center: NDArray;
    axis_lengths: NDArray;
    theta: number;

    constructor(center: ArrayInput = [0, 0], axis_lengths: ArrayInput = [1, 1], theta = 0) {
      super();
      this.center = asNDArray(center, [2], 'float64');
      this.axis_lengths = asNDArray(axis_lengths, [2], 'float64');
      this.theta = Number(theta);
    }

    get params(): [NDArray, NDArray, number] {
      return [this.center, this.axis_lengths, this.theta];
    }

    static from_estimate(data: ArrayInput): EllipseModel {
      const m = new EllipseModel();
      if (!m.estimate(data)) {
        throw new Error('EllipseModel: estimation failed');
      }
      return m;
    }

    estimate(data: ArrayInput): boolean {
      return callWasm(() =>
        withInputBuffer(mod, data, (ptr, dt, sh) => {
          const res = mod.measure_fit_ellipse(ptr, dt, sh);
          if (!res.ok) return false;
          this.center = new NDArray(new Float64Array([res.cx, res.cy]), [2], 'float64');
          this.axis_lengths = new NDArray(new Float64Array([res.a, res.b]), [2], 'float64');
          this.theta = res.theta;
          return true;
        })
      );
    }

    residuals(data: ArrayInput): NDArray {
      const cx = Number(this.center.data[0]);
      const cy = Number(this.center.data[1]);
      const a = Number(this.axis_lengths.data[0]);
      const b = Number(this.axis_lengths.data[1]);
      return callWasm(() =>
        withInputBuffer(mod, data, (ptr, dt, sh) =>
          readOutputArray(mod, mod.measure_ellipse_residuals(ptr, dt, sh, cx, cy, a, b, this.theta))
        )
      );
    }

    predict_xy(t: ArrayInput, params?: [ArrayInput, ArrayInput, number]): NDArray {
      const c = params ? asNDArray(params[0], [2], 'float64') : this.center;
      const ax = params ? asNDArray(params[1], [2], 'float64') : this.axis_lengths;
      const th = params ? Number(params[2]) : this.theta;
      const cx = Number(c.data[0]);
      const cy = Number(c.data[1]);
      const a = Number(ax.data[0]);
      const b = Number(ax.data[1]);
      return callWasm(() =>
        withInputBuffer(mod, t, (ptr, dt, sh) =>
          readOutputArray(mod, mod.measure_predict_ellipse(ptr, dt, sh, cx, cy, a, b, th))
        )
      );
    }
  }

  class LineModelND extends RansacModelProtocol {
    origin: NDArray | null;
    direction: NDArray | null;

    constructor(origin?: ArrayInput | null, direction?: ArrayInput | null) {
      super();
      if (origin === undefined && direction === undefined) {
        this.origin = null;
        this.direction = null;
      } else if (origin !== undefined && origin !== null && direction !== undefined && direction !== null) {
        const o = asNDArray(origin, undefined, 'float64').reshape(-1);
        const d = asNDArray(direction, undefined, 'float64').reshape(-1);
        if (o.size !== d.size) {
          throw new Error('Direction vector should be same length as origin point.');
        }
        this.origin = o;
        this.direction = d;
      } else {
        throw new Error('LineModelND requires both origin and direction');
      }
    }

    get params(): [NDArray | null, NDArray | null] {
      return [this.origin, this.direction];
    }

    static from_estimate(data: ArrayInput): LineModelND {
      const m = new LineModelND();
      if (!m.estimate(data)) {
        throw new Error('LineModelND: estimation failed');
      }
      return m;
    }

    estimate(data: ArrayInput): boolean {
      return callWasm(() =>
        withInputBuffer(mod, data, (ptr, dt, sh) => {
          const res = mod.measure_line_model_nd_fit(ptr, dt, sh);
          if (!res.ok) {
            res.origin.delete();
            res.direction.delete();
            return false;
          }
          this.origin = readOutputArray(mod, res.origin);
          this.direction = readOutputArray(mod, res.direction);
          return true;
        })
      );
    }

    resolveParams(params?: [ArrayInput, ArrayInput]): [NDArray, NDArray] {
      if (params) {
        if (params.length !== 2) throw new Error('Input `params` should be length 2');
        const o = asNDArray(params[0], undefined, 'float64').reshape(-1);
        const d = asNDArray(params[1], undefined, 'float64').reshape(-1);
        if (o.size !== d.size) throw new Error('Direction vector should be same length as origin point.');
        return [o, d];
      }
      if (!this.origin || !this.direction) {
        throw new Error('`params` argument must be specified when applied to uninitialized LineModelND');
      }
      return [this.origin, this.direction];
    }

    residuals(data: ArrayInput, params?: [ArrayInput, ArrayInput]): NDArray {
      const [origin, direction] = this.resolveParams(params);
      return callWasm(() =>
        withInputBuffer(mod, data, (ptr, dt, sh) =>
          withInputBuffer(mod, origin, (optr, odt, osh) =>
            withInputBuffer(mod, direction, (dptr, ddt, dsh) =>
              readOutputArray(mod, mod.measure_line_model_nd_residuals(ptr, dt, sh, optr, odt, osh, dptr, ddt, dsh))
            )
          )
        )
      );
    }

    predict(x: ArrayInput, axis = 0, params?: [ArrayInput, ArrayInput]): NDArray {
      const [origin, direction] = this.resolveParams(params);
      return callWasm(() =>
        withInputBuffer(mod, x, (ptr, dt, sh) =>
          withInputBuffer(mod, origin, (optr, odt, osh) =>
            withInputBuffer(mod, direction, (dptr, ddt, dsh) =>
              readOutputArray(mod, mod.measure_line_model_nd_predict(ptr, dt, sh, optr, odt, osh, dptr, ddt, dsh, axis | 0))
            )
          )
        )
      );
    }

    predict_x(y: ArrayInput, params?: [ArrayInput, ArrayInput]): NDArray {
      const pts = this.predict(y, 1, params);
      const n = pts.size / pts.shape[pts.ndim - 1];
      const d = pts.shape[pts.ndim - 1];
      const out = new Float64Array(n);
      for (let i = 0; i < n; ++i) out[i] = Number(pts.data[i * d]);
      return new NDArray(out, pts.shape.slice(0, -1), 'float64');
    }

    predict_y(x: ArrayInput, params?: [ArrayInput, ArrayInput]): NDArray {
      const pts = this.predict(x, 0, params);
      const n = pts.size / pts.shape[pts.ndim - 1];
      const d = pts.shape[pts.ndim - 1];
      const out = new Float64Array(n);
      for (let i = 0; i < n; ++i) out[i] = Number(pts.data[i * d + 1]);
      return new NDArray(out, pts.shape.slice(0, -1), 'float64');
    }
  }

  function approximate_polygon(coords: ArrayInput, tolerance: number): NDArray {
    return callWasm(() =>
      withInputBuffer(mod, coords, (ptr, dt, sh) =>
        readOutputArray(mod, mod.measure_approximate_polygon(ptr, dt, sh, Number(tolerance)))
      )
    );
  }

  function subdivide_polygon(coords: ArrayInput, degree = 2, preserve_ends = false): NDArray {
    return callWasm(() =>
      withInputBuffer(mod, coords, (ptr, dt, sh) =>
        readOutputArray(mod, mod.measure_subdivide_polygon(ptr, dt, sh, degree | 0, Boolean(preserve_ends)))
      )
    );
  }

  function points_in_poly(points: ArrayInput, verts: ArrayInput): NDArray {
    return callWasm(() =>
      withInputBuffer(mod, points, (pptr, pdt, psh) =>
        withInputBuffer(mod, verts, (vptr, vdt, vsh) =>
          readOutputArray(mod, mod.measure_points_in_poly(pptr, pdt, psh, vptr, vdt, vsh))
        )
      )
    );
  }

  function grid_points_in_poly(shape: readonly number[], verts: ArrayInput, binarize = true): NDArray {
    if (shape.length < 2) {
      throw new Error('polygon grid shape requires at least two dimensions');
    }
    const rows = Math.trunc(shape[0]);
    const cols = Math.trunc(shape[1]);
    return callWasm(() =>
      withInputBuffer(mod, verts, (vptr, vdt, vsh) =>
        readOutputArray(mod, mod.measure_grid_points_in_poly(rows, cols, vptr, vdt, vsh, Boolean(binarize)))
      )
    );
  }

  function block_reduce(
    image: ArrayInput,
    block_size: number | readonly number[] = 2,
    func: 'sum' | 'mean' | 'max' | 'min' | ((block: number[], kwargs?: Record<string, any>) => number) = 'sum',
    cval = 0,
    func_kwargs?: Record<string, any> | null,
  ): NDArray {
    const arr = asNDArray(image);
    const rank = arr.ndim;
    const blocks = typeof block_size === 'number'
      ? new Array<number>(rank).fill(Math.trunc(block_size))
      : [...block_size].map((x) => Math.trunc(x));
    if (blocks.length !== rank) {
      throw new Error('`block_size` must be a scalar or have the same length as `image.shape`');
    }
    for (const b of blocks) {
      if (b < 1) throw new Error('Down-sampling factors must be >= 1');
    }

    const isDefaultSum = (func === 'sum' || func === undefined || func === null)
      && (!func_kwargs || Object.keys(func_kwargs).length === 0);
    if (isDefaultSum) {
      return callWasm(() =>
        withInputBuffer(mod, arr, (ptr, dt, sh) => {
          const bVec = toVecDouble(mod, blocks);
          try {
            return readOutputArray(mod, mod.measure_block_reduce_sum(ptr, dt, sh, bVec, Number(cval)));
          } finally {
            bVec.delete();
          }
        })
      );
    }

    // Pad image and apply custom/builtin reducer over each block
    const paddedShape = arr.shape.map((s, d) => {
      const rem = s % blocks[d];
      return rem === 0 ? s : s + (blocks[d] - rem);
    });
    const outShape = paddedShape.map((s, d) => s / blocks[d]);
    const padN = paddedShape.reduce((a, b) => a * b, 1);
    const padded = new Float64Array(padN);
    padded.fill(Number(cval));

    const srcStrides = new Array<number>(rank).fill(1);
    const padStrides = new Array<number>(rank).fill(1);
    for (let d = rank - 2; d >= 0; --d) {
      srcStrides[d] = srcStrides[d + 1] * arr.shape[d + 1];
      padStrides[d] = padStrides[d + 1] * paddedShape[d + 1];
    }
    for (let idx = 0; idx < arr.size; ++idx) {
      let rem = idx;
      let dstIdx = 0;
      for (let d = 0; d < rank; ++d) {
        const coord = Math.floor(rem / srcStrides[d]);
        rem -= coord * srcStrides[d];
        dstIdx += coord * padStrides[d];
      }
      padded[dstIdx] = Number((arr.data as any)[idx]);
    }

    const outN = outShape.reduce((a, b) => a * b, 1);
    const blockVol = blocks.reduce((a, b) => a * b, 1);
    const out = new Float64Array(outN);
    const blockBuf = new Array<number>(blockVol);

    for (let outIdx = 0; outIdx < outN; ++outIdx) {
      let rem = outIdx;
      let base = 0;
      for (let d = rank - 1; d >= 0; --d) {
        const coord = rem % outShape[d];
        rem = Math.floor(rem / outShape[d]);
        base += coord * blocks[d] * padStrides[d];
      }
      for (let bIdx = 0; bIdx < blockVol; ++bIdx) {
        let brem = bIdx;
        let offset = base;
        for (let d = rank - 1; d >= 0; --d) {
          const bc = brem % blocks[d];
          brem = Math.floor(brem / blocks[d]);
          offset += bc * padStrides[d];
        }
        blockBuf[bIdx] = padded[offset];
      }
      if (func === 'mean') {
        let s = 0;
        for (let i = 0; i < blockVol; ++i) s += blockBuf[i];
        out[outIdx] = s / blockVol;
      } else if (func === 'max') {
        let m = -Infinity;
        for (let i = 0; i < blockVol; ++i) if (blockBuf[i] > m) m = blockBuf[i];
        out[outIdx] = m;
      } else if (func === 'min') {
        let m = Infinity;
        for (let i = 0; i < blockVol; ++i) if (blockBuf[i] < m) m = blockBuf[i];
        out[outIdx] = m;
      } else if (typeof func === 'function') {
        out[outIdx] = Number(func(blockBuf, func_kwargs ?? undefined));
      } else {
        throw new Error(`Unsupported block_reduce func: ${String(func)}`);
      }
    }
    return new NDArray(out, outShape, 'float64');
  }

  function blur_effect(
    image: ArrayInput,
    h_size = 11,
    channel_axis: number | null = null,
    reduce_func: ((vals: number[]) => number) | null = (vals) => Math.max(...vals),
  ): number | number[] {
    let arr = asNDArray(image);
    if (channel_axis !== null && channel_axis !== undefined) {
      const ax = channel_axis < 0 ? arr.ndim + channel_axis : channel_axis;
      if (!Number.isInteger(ax) || ax < 0 || ax >= arr.ndim) {
        throw new Error('channel_axis must be one of the image array dimensions');
      }
      if (arr.ndim < 2 || arr.ndim > 5) {
        throw new Error('blur_effect expects 1 to 4 spatial dimensions and a channel axis');
      }
      if (ax !== arr.ndim - 1) arr = arr.moveaxis(ax, -1);
      arr = callWasm(() =>
        withInputBuffer(mod, arr, (ptr, dt, sh) => readOutputArray(mod, mod.measure_rgb2gray(ptr, dt, sh)))
      );
    }
    const B = callWasm(() =>
      withInputBuffer(mod, arr, (ptr, dt, sh) => readOwnedNumbers(mod.measure_blur_effect(ptr, dt, sh, h_size | 0)))
    );
    return reduce_func === null ? B : reduce_func(B);
  }

  function moments_raw_to_central(moments_raw: NDArray): NDArray {
    const ndim = moments_raw.ndim;
    const order = moments_raw.shape[0] - 1;
    const outDtype = moments_raw.dtype === 'float32' ? 'float32' : 'float64';
    const raw = moments_raw.astype('float64');
    const out = NDArray.zeros(moments_raw.shape, 'float64');
    const m = raw.data as Float64Array;
    const dst = out.data as Float64Array;

    if (ndim === 2 && order < 4) {
      const s = order + 1;
      const at = (r: number, c: number) => m[r * s + c];
      const put = (r: number, c: number, v: number) => { dst[r * s + c] = v; };
      const cx = at(1, 0) / at(0, 0);
      const cy = at(0, 1) / at(0, 0);
      put(0, 0, at(0, 0));
      if (order > 1) {
        put(1, 1, at(1, 1) - cx * at(0, 1));
        put(2, 0, at(2, 0) - cx * at(1, 0));
        put(0, 2, at(0, 2) - cy * at(0, 1));
      }
      if (order > 2) {
        put(2, 1, at(2, 1) - 2 * cx * at(1, 1) - cy * at(2, 0) + cx * cx * at(0, 1) + cy * cx * at(1, 0));
        put(1, 2, at(1, 2) - 2 * cy * at(1, 1) - cx * at(0, 2) + 2 * cy * cx * at(0, 1));
        put(3, 0, at(3, 0) - 3 * cx * at(2, 0) + 2 * cx * cx * at(1, 0));
        put(0, 3, at(0, 3) - 3 * cy * at(0, 2) + 2 * cy * cy * at(0, 1));
      }
      return outDtype === 'float32' ? out.astype('float32') : out;
    }

    if (ndim === 3 && order < 4) {
      const s = order + 1;
      const at = (a: number, b: number, c: number) => m[(a * s + b) * s + c];
      const put = (a: number, b: number, c: number, v: number) => { dst[(a * s + b) * s + c] = v; };
      const m000 = at(0, 0, 0);
      const cx = at(1, 0, 0) / m000;
      const cy = at(0, 1, 0) / m000;
      const cz = at(0, 0, 1) / m000;
      put(0, 0, 0, m000);
      if (order > 1) {
        put(0, 0, 2, -cz * at(0, 0, 1) + at(0, 0, 2));
        put(0, 1, 1, -cy * at(0, 0, 1) + at(0, 1, 1));
        put(0, 2, 0, -cy * at(0, 1, 0) + at(0, 2, 0));
        put(1, 0, 1, -cx * at(0, 0, 1) + at(1, 0, 1));
        put(1, 1, 0, -cx * at(0, 1, 0) + at(1, 1, 0));
        put(2, 0, 0, -cx * at(1, 0, 0) + at(2, 0, 0));
      }
      if (order > 2) {
        put(0, 0, 3, 2 * cz * cz * at(0, 0, 1) - 3 * cz * at(0, 0, 2) + at(0, 0, 3));
        put(0, 1, 2, -cy * at(0, 0, 2) + 2 * cz * (cy * at(0, 0, 1) - at(0, 1, 1)) + at(0, 1, 2));
        put(0, 2, 1, cy * cy * at(0, 0, 1) - 2 * cy * at(0, 1, 1) + cz * (cy * at(0, 1, 0) - at(0, 2, 0)) + at(0, 2, 1));
        put(0, 3, 0, 2 * cy * cy * at(0, 1, 0) - 3 * cy * at(0, 2, 0) + at(0, 3, 0));
        put(1, 0, 2, -cx * at(0, 0, 2) + 2 * cz * (cx * at(0, 0, 1) - at(1, 0, 1)) + at(1, 0, 2));
        put(1, 1, 1, -cx * at(0, 1, 1) + cy * (cx * at(0, 0, 1) - at(1, 0, 1)) + cz * (cx * at(0, 1, 0) - at(1, 1, 0)) + at(1, 1, 1));
        put(1, 2, 0, -cx * at(0, 2, 0) - 2 * cy * (-cx * at(0, 1, 0) + at(1, 1, 0)) + at(1, 2, 0));
        put(2, 0, 1, cx * cx * at(0, 0, 1) - 2 * cx * at(1, 0, 1) + cz * (cx * at(1, 0, 0) - at(2, 0, 0)) + at(2, 0, 1));
        put(2, 1, 0, cx * cx * at(0, 1, 0) - 2 * cx * at(1, 1, 0) + cy * (cx * at(1, 0, 0) - at(2, 0, 0)) + at(2, 1, 0));
        put(3, 0, 0, 2 * cx * cx * at(1, 0, 0) - 3 * cx * at(2, 0, 0) + at(3, 0, 0));
      }
      return outDtype === 'float32' ? out.astype('float32') : out;
    }

    // General N-D raw-to-central formula
    const m0 = m[0];
    const centers = new Array<number>(ndim);
    for (let d = 0; d < ndim; ++d) {
      const idx = new Array<number>(ndim).fill(0);
      idx[d] = 1;
      centers[d] = getNDIndex(raw, idx) / m0;
    }
    const orders = new Array<number>(ndim).fill(0);
    const walkOrders = (dim: number, sumOrd: number) => {
      if (dim === ndim) {
        if (sumOrd > order) return;
        const idxs = new Array<number>(ndim).fill(0);
        let acc = 0;
        const walkIdxs = (d2: number) => {
          if (d2 === ndim) {
            let val = getNDIndex(raw, idxs);
            for (let k = 0; k < ndim; ++k) {
              val *= comb(orders[k], idxs[k]) * Math.pow(-centers[k], orders[k] - idxs[k]);
            }
            acc += val;
            return;
          }
          for (let j = 0; j <= orders[d2]; ++j) {
            idxs[d2] = j;
            walkIdxs(d2 + 1);
          }
        };
        walkIdxs(0);
        setNDIndex(out, orders, acc);
        return;
      }
      for (let o = 0; o <= order - sumOrd; ++o) {
        orders[dim] = o;
        walkOrders(dim + 1, sumOrd + o);
      }
    };
    walkOrders(0, 0);
    return outDtype === 'float32' ? out.astype('float32') : out;
  }

  function moments_central(
    image: ArrayInput,
    center: readonly number[] | NDArray | null = null,
    order = 3,
    options?: { spacing?: readonly number[] | null } | readonly number[] | null,
  ): NDArray {
    const spacingOpt = Array.isArray(options)
      ? options
      : options && typeof options === 'object' && 'spacing' in options
        ? (options as { spacing?: readonly number[] | null }).spacing
        : undefined;
    const arr = asNDArray(image);
    if (center === null || center === undefined) {
      const raw = moments(arr, order, spacingOpt ? { spacing: spacingOpt } : undefined);
      return moments_raw_to_central(raw);
    }
    const centerArr = center instanceof NDArray ? Array.from(center.data as any, Number) : [...center];
    const sp = normalizeSpacing(spacingOpt, arr.ndim);
    const useF32 = arr.dtype === 'float32';
    const workDtype = useF32 ? 'float32' : 'float64';
    let calc = arr.dtype === workDtype ? arr : arr.astype(workDtype);
    const K = order + 1;

    for (let dim = 0; dim < arr.ndim; ++dim) {
      const len = arr.shape[dim];
      const powersBuf = useF32 ? new Float32Array(len * K) : new Float64Array(len * K);
      const cVal = centerArr[dim];
      const sVal = sp[dim];
      for (let i = 0; i < len; ++i) {
        const delta = i * sVal - cVal;
        let p = 1;
        for (let k = 0; k < K; ++k) {
          powersBuf[i * K + k] = k === 0 ? 1 : p;
          p *= delta;
        }
      }
      const powers = new NDArray(powersBuf, [len, K], workDtype);
      calc = callWasm(() =>
        withInputBuffer(mod, calc, (cptr, cdt, csh) =>
          withInputBuffer(mod, powers, (pptr, pdt, psh) =>
            readOutputArray(mod, mod.measure_moments_project(cptr, cdt, csh, pptr, pdt, psh, dim))
          )
        )
      );
    }
    return calc;
  }

  function moments(
    image: ArrayInput,
    order = 3,
    options?: { spacing?: readonly number[] | null } | readonly number[] | null,
  ): NDArray {
    const arr = asNDArray(image);
    const origin = new Array<number>(arr.ndim).fill(0);
    return moments_central(arr, origin, order, options);
  }

  function centroid(
    image: ArrayInput,
    options?: { spacing?: readonly number[] | null } | readonly number[] | null,
  ): NDArray {
    const arr = asNDArray(image);
    const M = moments(arr, 1, options);
    const m0 = Number(M.data[0]);
    const out = new Float64Array(arr.ndim);
    for (let d = 0; d < arr.ndim; ++d) {
      const idx = new Array<number>(arr.ndim).fill(0);
      idx[d] = 1;
      out[d] = getNDIndex(M, idx) / m0;
    }
    return new NDArray(out, [arr.ndim], 'float64');
  }

  function inertia_tensor(
    image: ArrayInput,
    mu: NDArray | null = null,
    options?: { spacing?: readonly number[] | null } | readonly number[] | null,
  ): NDArray {
    const arr = asNDArray(image);
    const ndim = arr.ndim;
    const m = mu ?? moments_central(arr, null, 2, options);
    const dtype = m.dtype === 'float32' ? 'float32' : 'float64';
    const mu0 = Number(m.data[0]);
    const diagBuf = dtype === 'float32' ? new Float32Array(ndim) : new Float64Array(ndim);
    let total = 0;
    for (let d = 0; d < ndim; ++d) {
      const idx = new Array<number>(ndim).fill(0);
      idx[d] = 2;
      const v = getNDIndex(m, idx);
      diagBuf[d] = v;
      total += v;
    }
    const pairCount = (ndim * (ndim - 1)) / 2;
    const mixBuf = dtype === 'float32' ? new Float32Array(pairCount) : new Float64Array(pairCount);
    let p = 0;
    for (let i = 0; i < ndim; ++i) {
      for (let j = i + 1; j < ndim; ++j) {
        const idx = new Array<number>(ndim).fill(0);
        idx[i] = 1;
        idx[j] = 1;
        mixBuf[p++] = getNDIndex(m, idx);
      }
    }
    const diagArr = new NDArray(diagBuf, [ndim], dtype);
    const mixArr = new NDArray(mixBuf, [pairCount], dtype);
    return callWasm(() =>
      withInputBuffer(mod, diagArr, (dptr, ddt, dsh) =>
        withInputBuffer(mod, mixArr, (mptr, mdt, msh) =>
          readOutputArray(mod, mod.measure_inertia_tensor(dptr, ddt, dsh, mptr, mdt, msh, total, mu0))
        )
      )
    );
  }

  function inertia_tensor_eigvals(
    image: ArrayInput,
    mu: NDArray | null = null,
    T: NDArray | null = null,
    options?: { spacing?: readonly number[] | null } | readonly number[] | null,
  ): number[] {
    const tensor = T ?? inertia_tensor(image, mu, options);
    return callWasm(() =>
      withInputBuffer(mod, tensor, (ptr, dt, sh) => readOwnedNumbers(mod.measure_inertia_eigvals(ptr, dt, sh)))
    );
  }

  function moments_coords_central(
    coords: ArrayInput,
    center: readonly number[] | number | null = null,
    order = 3,
  ): NDArray {
    const arr = asNDArray(coords);
    if (arr.size === 0) throw new Error('The parameter `image` cannot be an empty array');
    if (arr.ndim !== 2) throw new Error('The parameter `image` must be a 2-dimensional array');
    const [N, D] = arr.shape;
    const useF32 = arr.dtype === 'float32';
    const workDtype = useF32 ? 'float32' : 'float64';

    const centerVec = new Array<number>(D).fill(0);
    if (center === null || center === undefined) {
      for (let i = 0; i < N; ++i) {
        for (let d = 0; d < D; ++d) centerVec[d] += Number(arr.data[i * D + d]);
      }
      for (let d = 0; d < D; ++d) centerVec[d] /= N;
    } else if (typeof center === 'number') {
      centerVec.fill(center);
    } else {
      for (let d = 0; d < D; ++d) centerVec[d] = Number(center[d]);
    }

    const K = order + 1;
    const powersBuf = useF32 ? new Float32Array(N * D * K) : new Float64Array(N * D * K);
    for (let i = 0; i < N; ++i) {
      for (let d = 0; d < D; ++d) {
        const val = Number(arr.data[i * D + d]) - centerVec[d];
        let p = 1;
        for (let k = 0; k < K; ++k) {
          powersBuf[(i * D + d) * K + k] = k === 0 ? 1 : p;
          p *= val;
        }
      }
    }
    const powers = new NDArray(powersBuf, [N, D, K], workDtype);
    return callWasm(() =>
      withInputBuffer(mod, powers, (ptr, dt, sh) =>
        readOutputArray(mod, mod.measure_moments_coords_reduce(ptr, dt, sh))
      )
    );
  }

  function moments_coords(coords: ArrayInput, order = 3): NDArray {
    return moments_coords_central(coords, 0, order);
  }

  function moments_normalized(mu: ArrayInput, order = 3, spacing: readonly number[] | null = null): NDArray {
    const arr = asNDArray(mu);
    for (const s of arr.shape) {
      if (s <= order) {
        throw new Error('Shape of image moments must be >= `order`');
      }
    }
    if (order === 3 && spacing === null && arr.ndim === 2 && arr.shape[0] === 4 && arr.shape[1] === 4) {
      return callWasm(() =>
        withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.measure_moments_normalize_default(ptr, dt, sh))
        )
      );
    }
    const sp = normalizeSpacing(spacing, arr.ndim);
    const scale = Math.min(...sp);
    const mu0 = Number(arr.data[0]);
    const out = NDArray.zeros(arr.shape, arr.dtype === 'float32' ? 'float32' : 'float64');
    const powIdx = new Array<number>(arr.ndim).fill(0);
    const walk = (dim: number, sumP: number) => {
      if (dim === arr.ndim) {
        if (sumP < 2) {
          setNDIndex(out, powIdx, NaN);
        } else {
          const first = getNDIndex(arr, powIdx) / Math.pow(scale, sumP);
          const denom = Math.pow(mu0, sumP / arr.ndim + 1);
          setNDIndex(out, powIdx, first / denom);
        }
        return;
      }
      for (let p = 0; p <= order; ++p) {
        powIdx[dim] = p;
        walk(dim + 1, sumP + p);
      }
    };
    walk(0, 0);
    return out;
  }

  function moments_hu(nu: ArrayInput): NDArray {
    return callWasm(() =>
      withInputBuffer(mod, nu, (ptr, dt, sh) =>
        readOutputArray(mod, mod.measure_moments_hu(ptr, dt, sh))
      )
    );
  }

  function euler_number(image: ArrayInput, connectivity: number | null = null): number {
    return callWasm(() =>
      withInputBuffer(mod, image, (ptr, dt, sh) =>
        mod.measure_euler_number(ptr, dt, sh, connectivity === null ? -1 : (connectivity | 0))
      )
    );
  }

  function perimeter(image: ArrayInput, neighborhood = 4): number {
    return callWasm(() =>
      withInputBuffer(mod, image, (ptr, dt, sh) =>
        mod.measure_perimeter(ptr, dt, sh, neighborhood | 0)
      )
    );
  }

  function perimeter_crofton(image: ArrayInput, directions = 4): number {
    return callWasm(() =>
      withInputBuffer(mod, image, (ptr, dt, sh) =>
        mod.measure_perimeter_crofton(ptr, dt, sh, directions | 0)
      )
    );
  }

  function shannon_entropy(image: ArrayInput, base: number | null = 2): number {
    const hasBase = base !== null && base !== undefined;
    return callWasm(() =>
      withInputBuffer(mod, image, (ptr, dt, sh) =>
        mod.measure_shannon_entropy(ptr, dt, sh, hasBase, hasBase ? Number(base) : 2.0)
      )
    );
  }

  function find_contours(
    image: ArrayInput,
    level: number | null = null,
    fully_connected: 'low' | 'high' = 'low',
    positive_orientation: 'low' | 'high' = 'low',
    maskOrOpts?: ArrayInput | { mask?: ArrayInput | null } | null,
  ): NDArray[] {
    const mask = maskOrOpts && !(maskOrOpts instanceof NDArray) && !Array.isArray(maskOrOpts) && !ArrayBuffer.isView(maskOrOpts)
      ? (maskOrOpts as { mask?: ArrayInput | null }).mask ?? null
      : (maskOrOpts as ArrayInput | null | undefined) ?? null;
    if (fully_connected !== 'low' && fully_connected !== 'high') {
      throw new Error("fully_connected must be 'low' or 'high'");
    }
    if (positive_orientation !== 'low' && positive_orientation !== 'high') {
      throw new Error("positive_orientation must be 'low' or 'high'");
    }
    const hasLevel = level !== null && level !== undefined;
    return callWasm(() =>
      withInputBuffer(mod, image, (ptr, dt, sh) =>
        withOptionalInputBuffer(mod, mask, (mptr, mdt, msh) =>
          readOutputArrayList(
            mod,
            mod.measure_find_contours(
              ptr, dt, sh, hasLevel, hasLevel ? Number(level) : 0.0,
              fully_connected === 'high', positive_orientation === 'high',
              mptr, mdt, msh,
            ),
          )
        )
      )
    );
  }

  function find_contours_hierarchy(
    image: ArrayInput,
    modeOrOpts: ContourMode | FindContoursHierarchyOptions = 'tree',
    methodArg: ContourMethod = 'simple',
  ): [NDArray[], NDArray] {
    let mode: ContourMode = 'tree';
    let method: ContourMethod = methodArg;
    if (isOptionsObject(modeOrOpts)) {
      mode = modeOrOpts.mode ?? 'tree';
      method = modeOrOpts.method ?? methodArg;
    } else {
      mode = modeOrOpts;
    }

    const { points, offsets, hierarchy } = callWasm(() =>
      withInputBuffer(mod, image, (ptr, dt, sh) => {
        const res = mod.measure_find_contours_hierarchy(ptr, dt, sh, mode, method);
        let pts: NDArray;
        let offs: NDArray;
        try {
          pts = readOutputArray(mod, res.points);
        } catch (err) {
          try { res.offsets?.delete?.(); } catch {}
          try { res.hierarchy?.delete?.(); } catch {}
          throw err;
        }
        try {
          offs = readOutputArray(mod, res.offsets);
        } catch (err) {
          try { res.hierarchy?.delete?.(); } catch {}
          throw err;
        }
        const hier = readOutputArray(mod, res.hierarchy);
        return { points: pts, offsets: offs, hierarchy: hier };
      })
    );

    const offData = offsets.data as Int32Array;
    const ptsData = points.data as Int32Array;
    const k = Math.max(0, offData.length - 1);
    const contours = new Array<NDArray>(k);
    for (let i = 0; i < k; ++i) {
      const start = offData[i];
      const end = offData[i + 1];
      const nPts = end - start;
      const buf = new Int32Array(nPts * 2);
      if (nPts > 0) {
        buf.set(ptsData.subarray(start * 2, end * 2));
      }
      contours[i] = new NDArray(buf, [nPts, 2], 'int32');
    }
    return [contours, hierarchy];
  }

  function intersection_coeff(image0_mask: ArrayInput, image1_mask: ArrayInput, mask: ArrayInput | null = null): number {
    return callWasm(() =>
      withInputBuffer(mod, image0_mask, (ptr0, dt0, sh0) =>
        withInputBuffer(mod, image1_mask, (ptr1, dt1, sh1) =>
          withOptionalInputBuffer(mod, mask, (mptr, mdt, msh) =>
            mod.measure_intersection_coeff(ptr0, dt0, sh0, ptr1, dt1, sh1, mptr, mdt, msh)
          )
        )
      )
    );
  }

  function manders_coloc_coeff(image0: ArrayInput, image1_mask: ArrayInput, mask: ArrayInput | null = null): number {
    return callWasm(() =>
      withInputBuffer(mod, image0, (ptr0, dt0, sh0) =>
        withInputBuffer(mod, image1_mask, (ptr1, dt1, sh1) =>
          withOptionalInputBuffer(mod, mask, (mptr, mdt, msh) =>
            mod.measure_manders_coloc_coeff(ptr0, dt0, sh0, ptr1, dt1, sh1, mptr, mdt, msh)
          )
        )
      )
    );
  }

  function manders_overlap_coeff(image0: ArrayInput, image1: ArrayInput, mask: ArrayInput | null = null): number {
    return callWasm(() =>
      withInputBuffer(mod, image0, (ptr0, dt0, sh0) =>
        withInputBuffer(mod, image1, (ptr1, dt1, sh1) =>
          withOptionalInputBuffer(mod, mask, (mptr, mdt, msh) =>
            mod.measure_manders_overlap_coeff(ptr0, dt0, sh0, ptr1, dt1, sh1, mptr, mdt, msh)
          )
        )
      )
    );
  }

  function pearson_corr_coeff(image0: ArrayInput, image1: ArrayInput, mask: ArrayInput | null = null): [number, number] {
    return callWasm(() =>
      withInputBuffer(mod, image0, (ptr0, dt0, sh0) =>
        withInputBuffer(mod, image1, (ptr1, dt1, sh1) =>
          withOptionalInputBuffer(mod, mask, (mptr, mdt, msh) => {
            const res = mod.measure_pearson_corr_coeff(ptr0, dt0, sh0, ptr1, dt1, sh1, mptr, mdt, msh);
            return [res.correlation, res.pValue];
          })
        )
      )
    );
  }

  function marching_cubes(
    volume: ArrayInput,
    level: number | null = null,
    options?: {
      spacing?: readonly number[];
      gradient_direction?: 'descent' | 'ascent';
      step_size?: number;
      allow_degenerate?: boolean;
      method?: 'lewiner' | 'lorensen';
      mask?: ArrayInput | null;
    },
  ): [NDArray, NDArray, NDArray, NDArray] {
    const spacing = options?.spacing ?? [1.0, 1.0, 1.0];
    const gradient_direction = options?.gradient_direction ?? 'descent';
    const step_size = options?.step_size ?? 1;
    const allow_degenerate = options?.allow_degenerate ?? true;
    const method = options?.method ?? 'lewiner';
    const mask = options?.mask ?? null;

    if (method !== 'lewiner' && method !== 'lorensen') {
      throw new Error("method should be either 'lewiner' or 'lorensen'");
    }
    if (gradient_direction !== 'descent' && gradient_direction !== 'ascent') {
      throw new Error(`Incorrect gradient_direction: ${gradient_direction}`);
    }
    const hasLevel = level !== null && level !== undefined;
    return callWasm(() =>
      withInputBuffer(mod, volume, (ptr, dt, sh) =>
        withOptionalInputBuffer(mod, mask, (mptr, mdt, msh) => {
          const spVec = toVecDouble(mod, spacing);
          try {
            const res = mod.measure_marching_cubes(
              ptr, dt, sh, hasLevel, hasLevel ? Number(level) : 0.0,
              spVec, gradient_direction === 'descent', Math.trunc(step_size),
              Boolean(allow_degenerate), method === 'lorensen', mptr, mdt, msh,
            );
            return [
              readOutputArray(mod, res.vertices),
              readOutputArray(mod, res.faces),
              readOutputArray(mod, res.normals),
              readOutputArray(mod, res.values),
            ];
          } finally {
            spVec.delete();
          }
        })
      )
    );
  }

  function mesh_surface_area(verts: ArrayInput, faces: ArrayInput): number {
    return callWasm(() =>
      withInputBuffer(mod, verts, (vptr, vdt, vsh) =>
        withInputBuffer(mod, faces, (fptr, fdt, fsh) =>
          mod.measure_mesh_surface_area(vptr, vdt, vsh, fptr, fdt, fsh)
        )
      )
    );
  }

  function profile_line(
    image: ArrayInput,
    src: readonly [number, number],
    dst: readonly [number, number],
    linewidth = 1,
    order: number | null = null,
    mode: 'reflect' | 'mirror' | 'nearest' | 'constant' | 'wrap' | 'grid-constant' | 'grid-wrap' = 'reflect',
    cval = 0.0,
    options?: { reduce_func?: ((vals: number[]) => number) | 'mean' | null },
  ): NDArray {
    const sampled = callWasm(() =>
      withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.measure_profile_line(
            ptr, dt, sh, Number(src[0]), Number(src[1]), Number(dst[0]), Number(dst[1]),
            linewidth | 0, order === null ? -1 : (order | 0), mode, Number(cval),
          ),
        )
      )
    );

    const reduceFunc = options?.reduce_func === undefined ? 'mean' : options.reduce_func;
    if (reduceFunc === null) return sampled;

    const length = sampled.shape[0];
    const lw = sampled.shape[1];
    const hasChannels = sampled.ndim === 3;
    const channels = hasChannels ? sampled.shape[2] : 1;
    const outShape = hasChannels ? [length, channels] : [length];
    const out = new Float64Array(length * channels);
    const data = sampled.data as any;

    for (let i = 0; i < length; ++i) {
      for (let ch = 0; ch < channels; ++ch) {
        if (reduceFunc === 'mean') {
          let sum = 0;
          for (let j = 0; j < lw; ++j) {
            sum += Number(data[(i * lw + j) * channels + ch]);
          }
          out[i * channels + ch] = sum / lw;
        } else {
          const slice = new Array<number>(lw);
          for (let j = 0; j < lw; ++j) {
            slice[j] = Number(data[(i * lw + j) * channels + ch]);
          }
          out[i * channels + ch] = Number(reduceFunc(slice));
        }
      }
    }
    return new NDArray(out, outShape, 'float64');
  }

  function label(
    label_image: ArrayInput,
    background: number | null = null,
    return_num = false,
    connectivity: number | null = null,
  ): NDArray | [NDArray, number] {
    const arr = asNDArray(label_image);
    const conn = connectivity ?? arr.ndim;
    if (!Number.isInteger(conn) || conn < 1 || conn > arr.ndim) {
      throw new RangeError('Connectivity must be between 1 and image.ndim');
    }
    const hasBg = background !== null && background !== undefined;
    const rawLabel = mod._slimcv_label_bool_2d_raw;
    if (
      typeof rawLabel === 'function' &&
      arr.dtype === 'bool' &&
      arr.ndim === 2 &&
      (!hasBg || background === 0 || background === 1)
    ) {
      const bgVal = hasBg && background === 1 ? 1 : 0;
      let numLabels = 0;
      const labels = callRawArrayOp(mod, arr, 'int32', arr.shape, null, (inPtr, _inDt, outPtr, _outDt, metaPtr) => {
        const rc = rawLabel.call(mod, inPtr, arr.shape[0], arr.shape[1], bgVal, conn, outPtr, metaPtr);
        if (rc === 0) {
          numLabels = mod.HEAPF64[metaPtr >> 3];
        }
        return rc;
      });
      if (labels !== null) {
        return return_num ? [labels, numLabels] : labels;
      }
    }
    const res = callWasm(() =>
      withInputBuffer(mod, arr, (ptr, dt, sh) => {
        const out = mod.measure_label(ptr, dt, sh, hasBg, hasBg ? Number(background) : 0.0, conn);
        return [readOutputArray(mod, out.labels), out.numLabels] as [NDArray, number];
      })
    );
    return return_num ? res : res[0];
  }

  function ransac<T extends RansacModelProtocol>(
    data: ArrayInput | ArrayInput[],
    model_class: { new (...args: any[]): T; from_estimate?: (d: any) => T },
    min_samples: number,
    residual_threshold: number,
    is_data_valid: ((...args: any[]) => boolean) | null = null,
    is_model_valid: ((model: T, ...args: any[]) => boolean) | null = null,
    max_trials = 100,
    stop_sample_num = Infinity,
    stop_residuals_sum = 0,
    stop_probability = 1,
    rng: number | (() => number) | null = null,
    initial_inliers: ArrayInput | null = null,
  ): [T | null, NDArray | null] {
    const isTupleData = Array.isArray(data) && (data.length === 0 || data[0] instanceof NDArray || ArrayBuffer.isView(data[0]) || Array.isArray(data[0]));
    const arrays: NDArray[] = isTupleData
      ? (data as ArrayInput[]).map((d) => asNDArray(d))
      : [asNDArray(data as ArrayInput)];
    if (arrays.length === 0) throw new Error('RANSAC requires non-empty data');
    const samples = arrays[0].shape[0];
    if (!(min_samples > 0 && min_samples <= samples)) {
      throw new Error(`min_samples must be in range (0, ${samples}]`);
    }
    if (residual_threshold < 0) throw new Error('residual_threshold must be >= 0');
    if (max_trials < 0) throw new Error('max_trials must be >= 0');
    if (!(stop_probability >= 0 && stop_probability <= 1)) {
      throw new Error('stop_probability must be in range [0, 1]');
    }

    const gatherSubset = (indices: number[]): NDArray[] =>
      arrays.map((arr) => {
        const rowLen = arr.ndim === 1 ? 1 : arr.size / arr.shape[0];
        const outBuf = allocTypedArray(arr.dtype, indices.length * rowLen);
        const dst = outBuf as any;
        const src = arr.data as any;
        for (let i = 0; i < indices.length; ++i) {
          const base = indices[i] * rowLen;
          for (let k = 0; k < rowLen; ++k) dst[i * rowLen + k] = src[base + k];
        }
        const outShape = [indices.length, ...arr.shape.slice(1)];
        return new NDArray(outBuf, outShape, arr.dtype);
      });

    const fitModel = (subset: NDArray[]): T | null => {
      const arg = subset.length === 1 ? subset[0] : subset;
      if (typeof model_class.from_estimate === 'function') {
        try {
          return model_class.from_estimate(arg);
        } catch {
          return null;
        }
      }
      const m = new model_class();
      return m.estimate(arg) ? m : null;
    };

    const rand = makeSeededRng(rng);
    let currentIndices: number[];
    if (initial_inliers !== null && initial_inliers !== undefined) {
      const initArr = asNDArray(initial_inliers);
      if (initArr.shape[0] !== samples) {
        throw new Error('initial_inliers length must match sample count');
      }
      currentIndices = [];
      for (let i = 0; i < samples; ++i) {
        if (initArr.data[i]) currentIndices.push(i);
      }
    } else {
      currentIndices = sampleWithoutReplacement(samples, min_samples, rand);
    }

    let bestInliers: Uint8Array | null = null;
    let bestCount = 0;
    let bestError = Infinity;
    let trials = max_trials;

    for (let trial = 0; trial < trials; ++trial) {
      const subset = gatherSubset(currentIndices);
      currentIndices = sampleWithoutReplacement(samples, min_samples, rand);

      if (is_data_valid && !is_data_valid(...subset)) continue;
      const model = fitModel(subset);
      if (!model) continue;
      if (is_model_valid && !is_model_valid(model, ...subset)) continue;

      const rawRes = arrays.length === 1 ? model.residuals(arrays[0]) : (model.residuals as any)(...arrays);
      const resData = rawRes.data;
      const inliers = new Uint8Array(samples);
      let count = 0;
      let errSum = 0;
      for (let i = 0; i < samples; ++i) {
        const r = Math.abs(Number(resData[i]));
        if (r < residual_threshold) {
          inliers[i] = 1;
          ++count;
        }
        errSum += r * r;
      }

      if (count > bestCount || (count === bestCount && errSum < bestError)) {
        bestInliers = inliers;
        bestCount = count;
        bestError = errSum;
        const limit = mod.measure_ransac_trial_limit(count, samples, min_samples, stop_probability);
        trials = Math.min(trials, limit);
        if (count >= stop_sample_num || errSum <= stop_residuals_sum) break;
      }
    }

    if (!bestInliers || bestCount === 0) {
      return [null, null];
    }
    const finalIndices: number[] = [];
    for (let i = 0; i < samples; ++i) {
      if (bestInliers[i]) finalIndices.push(i);
    }
    const finalSubset = gatherSubset(finalIndices);
    const bestModel = fitModel(finalSubset);
    return [bestModel, new NDArray(bestInliers, [samples], 'bool')];
  }

  const EMPTY_EXTRA_PROPS: Array<(mask: NDArray, intensity?: NDArray | null) => any> = [];

  function fillRegion(mask: NDArray): NDArray {
    if (mask.ndim === 1) return lineHull(mask);
    if (mask.ndim === 2) return binaryFillHoles2D(mask);
    if (mask.ndim === 3) return binaryFillHoles3D(mask);
    // A full-connectivity background component is exterior iff it touches
    // either boundary of at least one spatial axis.
    const [components, count] = label(mask, 1, true, mask.ndim) as [NDArray, number];
    const ids = components.data as Int32Array;
    const exterior = new Uint8Array(count + 1);
    for (let d = 0; d < mask.ndim; ++d) {
      const step = mask.strides[d];
      const block = step * mask.shape[d];
      for (let base = 0; base < ids.length; base += block) {
        for (let i = base; i < base + step; ++i) {
          exterior[ids[i]] = 1;
          exterior[ids[i + block - step]] = 1;
        }
      }
    }
    exterior[0] = 0;
    const filled = new Uint8Array(ids.length);
    for (let i = 0; i < ids.length; ++i) filled[i] = 1 - exterior[ids[i]];
    return new NDArray(filled, mask.shape, 'bool');
  }

  class RegionProperties {
    readonly label: number;
    readonly slice: Array<[number, number]>;
    readonly bbox: number[];
    readonly _ndim: number;
    readonly _spacing: number[];
    readonly _offset: number[];
    _stateHolder: { handle: any };
    _index: number;
    _intensityImage: NDArray | null;
    _cacheEnabled: boolean;
    _cache: Map<string, any> | null = null;
    _extraProps: Record<string, (mask: NDArray, intensity?: NDArray | null) => any> | null = null;

    constructor(
      stateHolder: { handle: any },
      index: number,
      labelVal: number,
      slice: Array<[number, number]>,
      bbox: number[],
      intensityImage: NDArray | null,
      cache: boolean,
      spacing: number[],
      offset: number[],
      extraProps: Array<(mask: NDArray, intensity?: NDArray | null) => any>,
    ) {
      this._stateHolder = stateHolder;
      this._index = index;
      if (!Number.isSafeInteger(labelVal)) throw new RangeError('Region label exceeds the safe integer range');
      this.label = labelVal;
      this._ndim = slice.length;
      this.slice = slice;
      this.bbox = bbox;
      this._intensityImage = intensityImage;
      this._cacheEnabled = cache;
      this._spacing = spacing;
      this._offset = offset;
      if (extraProps.length > 0) {
        const extras: Record<string, (mask: NDArray, intensity?: NDArray | null) => any> = {};
        for (const fn of extraProps) {
          const name = fn.name || 'extra';
          if (name in this) continue;
          extras[name] = fn;
          Object.defineProperty(this, name, {
            enumerable: true,
            get: () => this.cached(name, () => {
              const mask = this.image;
              if (fn.length <= 1) return fn(mask);
              const intensity = this.image_intensity;
              if (!intensity || fn.length !== 2)
                throw new Error(`Extra property ${name} requires a mask and optionally an intensity image`);
              return regionChannels(intensity, this._ndim, (channel) => fn(mask, channel));
            }),
          });
        }
        this._extraProps = extras;
      }
    }

    cached<T>(key: string, compute: () => T): T {
      if (this._cacheEnabled && this._cache !== null && this._cache.has(key)) {
        return this._cache.get(key) as T;
      }
      const val = compute();
      if (this._cacheEnabled) {
        if (this._cache === null) this._cache = new Map();
        this._cache.set(key, val);
      }
      return val;
    }

    get image(): NDArray {
      return this.cached('image', () =>
        callWasm(() => readOutputArray(mod, this._stateHolder.handle.regionMask(this._index)))
      );
    }

    get image_intensity(): NDArray | null {
      return this.cached('image_intensity', () =>
        this._intensityImage ? sliceNDArray(this._intensityImage, this.slice, this.image) : null
      );
    }

    get num_pixels(): number {
      return this.cached('num_pixels', () => {
        // Labels are an immutable WASM snapshot. Avoid allocating a mask for
        // scalar-only tables, but respect edits to an exposed cached mask.
        if (!this._cache?.has('image')) return this._stateHolder.handle.regionPopulation(this._index);
        const data = this.image.data as Uint8Array;
        let cnt = 0;
        for (let i = 0; i < data.length; ++i) if (data[i]) ++cnt;
        return cnt;
      });
    }

    get area(): number {
      return this.cached('area', () => {
        const pixelArea = this._spacing.reduce((a, b) => a * b, 1.0);
        return this._stateHolder.handle.regionScaledCount(this.num_pixels, pixelArea);
      });
    }

    get area_bbox(): number {
      return this.cached('area_bbox', () => {
        const pixelArea = this._spacing.reduce((a, b) => a * b, 1.0);
        const size = this.slice.reduce((n, [lo, hi]) => n * (hi - lo), 1);
        return this._stateHolder.handle.regionScaledCount(size, pixelArea);
      });
    }

    get bbox_area(): number {
      return this.area_bbox;
    }

    get extent(): number {
      return this.cached('extent', () => this._stateHolder.handle.regionExtent(this.area, this.area_bbox));
    }

    get coords(): NDArray {
      return this.cached('coords', () => {
        const raw = callWasm(() => readOutputArray(mod, this._stateHolder.handle.regionCoords(this._index)));
        if (this._offset.every((v) => v === 0)) return raw;
        const wide = this._offset.some((v, d) => !Number.isInteger(v)
          || this.slice[d][0] + v < -2147483648 || this.slice[d][1] - 1 + v > 2147483647);
        const shifted = wide ? raw.astype('float64') : raw;
        const data = shifted.data as Int32Array | Float64Array;
        for (let i = 0; i < data.length; i += this._ndim)
          for (let d = 0; d < this._ndim; ++d) data[i + d] += this._offset[d];
        return shifted;
      });
    }

    get coords_scaled(): NDArray {
      return this.cached('coords_scaled', () => {
        // Scale the unshifted index, then add the offset exactly once.
        const c = this._offset.every((v) => v === 0) ? this.coords
          : callWasm(() => readOutputArray(mod, this._stateHolder.handle.regionCoords(this._index)));
        const src = c.data as Int32Array;
        const out = new Float64Array(src.length);
        for (let i = 0; i < src.length; i += this._ndim)
          for (let d = 0; d < this._ndim; ++d)
            out[i + d] = src[i + d] * this._spacing[d] + this._offset[d];
        return new NDArray(out, c.shape, 'float64');
      });
    }

    get centroid_local(): NDArray {
      return this.cached('centroid_local', () => centroid(this.image, { spacing: this._spacing }));
    }

    get centroid(): NDArray {
      return this.cached('centroid', () => {
        const local = this.centroid_local;
        const out = new Float64Array(this._ndim);
        for (let d = 0; d < this._ndim; ++d) {
          out[d] = Number(local.data[d]) + this.slice[d][0] * this._spacing[d] + this._offset[d];
        }
        return new NDArray(out, [this._ndim], 'float64');
      });
    }

    get moments(): NDArray {
      return this.cached('moments', () => moments(this.image, 3, { spacing: this._spacing }));
    }

    get moments_central(): NDArray {
      return this.cached('moments_central', () =>
        moments_central(this.image, Array.from(this.centroid_local.data as Float64Array), 3, { spacing: this._spacing })
      );
    }

    get moments_normalized(): NDArray {
      return this.cached('moments_normalized', () =>
        moments_normalized(this.moments_central, 3, this._spacing)
      );
    }

    get moments_hu(): NDArray {
      if (this._ndim !== 2) throw new Error('moments_hu in regionprops is only implemented for 2D');
      return this.cached('moments_hu', () => moments_hu(this.moments_normalized));
    }

    get inertia_tensor(): NDArray {
      return this.cached('inertia_tensor', () =>
        inertia_tensor(this.image, this.moments_central, { spacing: this._spacing })
      );
    }

    get inertia_tensor_eigvals(): number[] {
      return this.cached('inertia_tensor_eigvals', () =>
        inertia_tensor_eigvals(this.image, null, this.inertia_tensor)
      );
    }

    get equivalent_diameter_area(): number {
      if (this._ndim === 1) return this.area;
      if (this._ndim === 2) return 2 * Math.sqrt(this.area / Math.PI);
      if (this._ndim === 3) return Math.cbrt((6 * this.area) / Math.PI);
      return (32 * this.area / (Math.PI * Math.PI)) ** 0.25;
    }

    axisLength(major: boolean): number {
      if (this._ndim === 1) {
        const mu = this.moments_central.data;
        return 2 * Math.sqrt(3 * Number(mu[2]) / Number(mu[0]));
      }
      const eigs = this.inertia_tensor_eigvals;
      if (this._ndim === 2) return 4 * Math.sqrt(eigs[major ? 0 : 1]);
      const trace = eigs.reduce((s, e) => s + e, 0) / (this._ndim - 1);
      const variance = trace - eigs[major ? this._ndim - 1 : 0];
      return 2 * Math.sqrt((this._ndim + 2) * Math.max(0, variance));
    }

    get axis_major_length(): number {
      return this.axisLength(true);
    }

    get major_axis_length(): number {
      return this.axis_major_length;
    }

    get axis_minor_length(): number {
      return this.axisLength(false);
    }

    get minor_axis_length(): number {
      return this.axis_minor_length;
    }

    get eccentricity(): number {
      if (this._ndim !== 2) throw new Error('eccentricity is 2D only');
      const [l1, l2] = this.inertia_tensor_eigvals;
      if (l1 === 0) return 0;
      return Math.sqrt(1 - l2 / l1);
    }

    get orientation(): number {
      if (this._ndim !== 2) throw new Error('orientation is 2D only');
      const mu = this.moments_central;
      const s = mu.shape[1];
      const mu00 = Number(mu.data[0]);
      const a = Number(mu.data[2 * s]) / mu00;
      const b = Number(mu.data[1 * s + 1]) / mu00;
      const c = Number(mu.data[2]) / mu00;
      if (a - c === 0) return b < 0 ? -Math.PI / 4 : Math.PI / 4;
      return 0.5 * Math.atan2(2 * b, a - c);
    }

    get perimeter(): number {
      if (this._ndim !== 2) throw new Error('perimeter is 2D only');
      return this.cached('perimeter', () => perimeter(this.image, 4));
    }

    get perimeter_crofton(): number {
      if (this._ndim !== 2) throw new Error('perimeter_crofton is 2D only');
      return this.cached('perimeter_crofton', () => perimeter_crofton(this.image, 4));
    }

    get euler_number(): number {
      return this.cached('euler_number', () => {
        if (this._ndim === 2 || this._ndim === 3) return euler_number(this.image);
        return callWasm(() => withInputBuffer(mod, this.image, (ptr, dt, sh) =>
          mod.measure_regionprops_euler(ptr, dt, sh)
        ));
      });
    }

    get image_filled(): NDArray {
      return this.cached('image_filled', () => fillRegion(this.image));
    }

    get area_filled(): number {
      const d = this.image_filled.data as Uint8Array;
      let cnt = 0;
      for (let i = 0; i < d.length; ++i) if (d[i]) ++cnt;
      return cnt * this._spacing.reduce((a, b) => a * b, 1);
    }

    get filled_area(): number {
      return this.area_filled;
    }

    get image_convex(): NDArray {
      if (this._ndim > 2) throw new Error('image_convex is implemented for 1D and 2D only');
      return this.cached('image_convex', () => {
        const mask = this.image;
        if (this._ndim === 1) return lineHull(mask);
        const [h, w] = mask.shape;
        const pts: Array<[number, number]> = [];
        const d = mask.data as Uint8Array;
        for (let r = 0; r < h; ++r) {
          for (let c = 0; c < w; ++c) {
            if (d[r * w + c]) pts.push([r, c]);
          }
        }
        if (pts.length <= 2) return mask.copy();
        const hull = convexHull2D(pts);
        if (hull.length < 3) return mask.copy();
        const verts = new Float64Array(hull.length * 2);
        for (let i = 0; i < hull.length; ++i) {
          verts[2 * i] = hull[i][0];
          verts[2 * i + 1] = hull[i][1];
        }
        const grid = grid_points_in_poly([h, w], new NDArray(verts, [hull.length, 2], 'float64'), true);
        const gd = grid.data as Uint8Array;
        for (let i = 0; i < gd.length; ++i) gd[i] = gd[i] || d[i] ? 1 : 0;
        return grid;
      });
    }

    get area_convex(): number {
      const d = this.image_convex.data as Uint8Array;
      let cnt = 0;
      for (let i = 0; i < d.length; ++i) if (d[i]) ++cnt;
      return cnt * this._spacing.reduce((a, b) => a * b, 1);
    }

    get convex_area(): number {
      return this.area_convex;
    }

    get solidity(): number {
      return this.area / this.area_convex;
    }

    get feret_diameter_max(): number {
      if (this._ndim === 1) return Math.abs(this.area_convex);
      if (this._ndim > 3) throw new Error('feret_diameter_max is implemented for 1D, 2D and 3D only');
      return this.cached('feret_diameter_max', () => {
        const cs = this.coords_scaled;
        const n = cs.shape[0];
        if (n === 0) return 0;
        const d = cs.data as Float64Array;
        let pts: Array<[number, number]> | null = null;
        if (this._ndim === 2) {
          const all: Array<[number, number]> = new Array(n);
          for (let i = 0; i < n; ++i) all[i] = [d[2 * i], d[2 * i + 1]];
          pts = convexHull2D(all);
        }
        if (pts) {
          let maxD2 = 0;
          for (let i = 0; i < pts.length; ++i) {
            for (let j = i + 1; j < pts.length; ++j) {
              const dx = pts[i][0] - pts[j][0];
              const dy = pts[i][1] - pts[j][1];
              const d2 = dx * dx + dy * dy;
              if (d2 > maxD2) maxD2 = d2;
            }
          }
          return Math.sqrt(maxD2);
        }
        let maxD2 = 0;
        for (let i = 0; i < n; ++i) {
          for (let j = i + 1; j < n; ++j) {
            let d2 = 0;
            for (let k = 0; k < this._ndim; ++k) {
              const diff = d[i * this._ndim + k] - d[j * this._ndim + k];
              d2 += diff * diff;
            }
            if (d2 > maxD2) maxD2 = d2;
          }
        }
        return Math.sqrt(maxD2);
      });
    }

    intensityMaskedValues(): { vals: Float64Array; channels: number; count: number } {
      const inten = this.image_intensity;
      if (!inten) throw new Error('intensity_image was not provided to regionprops');
      const mask = this.image.data as Uint8Array;
      const spatialN = mask.length;
      const channels = inten.ndim > this._ndim ? inten.shape[this._ndim] : 1;
      let count = 0;
      for (let i = 0; i < spatialN; ++i) if (mask[i]) ++count;
      const vals = new Float64Array(count * channels);
      const src = inten.data;
      let pos = 0;
      for (let i = 0; i < spatialN; ++i) {
        if (!mask[i]) continue;
        for (let ch = 0; ch < channels; ++ch) {
          vals[pos * channels + ch] = Number(src[i * channels + ch]);
        }
        ++pos;
      }
      return { vals, channels, count };
    }

    intensityStatistic(kind: 'mean' | 'min' | 'max' | 'std'): number | NDArray {
      const image = this.image_intensity;
      if (!image) throw new Error('intensity_image was not provided to regionprops');
      const mask = this.image.data;
      const channels = image.shape[this._ndim] ?? 1;
      const result = new Float64Array(channels);
      if (kind === 'min') result.fill(Infinity);
      if (kind === 'max') result.fill(-Infinity);
      const mean = kind === 'std' ? this.intensity_mean : null;
      let count = 0;
      for (let i = 0; i < mask.length; ++i) {
        if (!mask[i]) continue;
        ++count;
        for (let c = 0; c < channels; ++c) {
          const v = Number(image.data[i * channels + c]);
          if (kind === 'min') result[c] = Math.min(result[c], v);
          else if (kind === 'max') result[c] = Math.max(result[c], v);
          else if (mean === null) result[c] += v;
          else {
            const delta = v - (typeof mean === 'number' ? mean : Number(mean.data[c]));
            result[c] += delta * delta;
          }
        }
      }
      if (kind === 'mean' || kind === 'std') {
        for (let c = 0; c < channels; ++c)
          result[c] = kind === 'mean' ? result[c] / count : Math.sqrt(result[c] / count);
      }
      return image.ndim === this._ndim ? result[0] : new NDArray(result, [channels], 'float64');
    }

    get intensity_mean(): number | NDArray {
      return this.cached('intensity_mean', () => this.intensityStatistic('mean'));
    }

    get intensity_min(): number | NDArray {
      return this.cached('intensity_min', () => this.intensityStatistic('min'));
    }

    get intensity_max(): number | NDArray {
      return this.cached('intensity_max', () => this.intensityStatistic('max'));
    }

    get intensity_std(): number | NDArray {
      return this.cached('intensity_std', () => this.intensityStatistic('std'));
    }

    get intensity_median(): number | NDArray {
      return this.cached('intensity_median', () => {
        const { vals, channels, count } = this.intensityMaskedValues();
        const sample = channels === 1 ? vals : new Float64Array(count);
        const result = new Float64Array(channels);
        for (let c = 0; c < channels; ++c) {
          if (channels > 1)
            for (let i = 0; i < count; ++i) sample[i] = vals[i * channels + c];
          sample.sort();
          const mid = Math.floor(count / 2);
          result[c] = !count || Number.isNaN(sample[count - 1]) ? NaN
            : count % 2 ? sample[mid] : (sample[mid - 1] + sample[mid]) / 2;
        }
        return this._intensityImage!.ndim === this._ndim ? result[0] : new NDArray(result, [channels], 'float64');
      });
    }

    weightedMaskedImage(): NDArray {
      const image = this.image_intensity;
      if (!image) throw new Error('intensity_image was not provided to regionprops');
      return image.dtype === 'float64' ? image : image.astype('float64');
    }

    get moments_weighted(): NDArray {
      return this.cached('moments_weighted', () =>
        regionChannels(this.weightedMaskedImage(), this._ndim, (plane) =>
          moments(plane, 3, { spacing: this._spacing }))
      );
    }

    get centroid_weighted_local(): NDArray {
      return this.cached('centroid_weighted_local', () =>
        regionChannels(this.weightedMaskedImage(), this._ndim, (plane) =>
          centroid(plane, { spacing: this._spacing }))
      );
    }

    get centroid_weighted(): NDArray {
      return this.cached('centroid_weighted', () => {
        const local = this.centroid_weighted_local;
        const channels = local.strides[0];
        const out = new Float64Array(local.size);
        for (let d = 0; d < this._ndim; ++d) {
          for (let c = 0; c < channels; ++c) {
            const j = d * channels + c;
            out[j] = Number(local.data[j]) + this.slice[d][0] * this._spacing[d] + this._offset[d];
          }
        }
        return new NDArray(out, local.shape, 'float64');
      });
    }

    get moments_weighted_central(): NDArray {
      return this.cached('moments_weighted_central', () => {
        const local = this.centroid_weighted_local;
        const center = new Array<number>(this._ndim);
        return regionChannels(this.weightedMaskedImage(), this._ndim, (plane, c) => {
          for (let d = 0; d < this._ndim; ++d) center[d] = Number(local.data[d * local.strides[0] + c]);
          return moments_central(plane, center, 3, { spacing: this._spacing });
        });
      });
    }

    get moments_weighted_normalized(): NDArray {
      return this.cached('moments_weighted_normalized', () =>
        regionChannels(this.moments_weighted_central, this._ndim, (mu) =>
          moments_normalized(mu, 3, this._spacing))
      );
    }

    get moments_weighted_hu(): NDArray {
      if (this._ndim !== 2) throw new Error('moments_weighted_hu is 2D only');
      return this.cached('moments_weighted_hu', () =>
        regionChannels(this.moments_weighted_normalized, this._ndim, moments_hu)
      );
    }
  }

  function regionprops(
    label_image: ArrayInput,
    intensity_image: ArrayInput | null = null,
    cache = true,
    options?: {
      extra_properties?: Array<(mask: NDArray, intensity?: NDArray | null) => any> | null;
      spacing?: number | readonly number[] | null;
      offset?: readonly number[] | null;
    },
  ): RegionProperties[] {
    const lblArr = asNDArray(label_image);
    const ndim = lblArr.ndim;
    if (ndim < 1 || ndim > 4) throw new Error('label_image must have 1 to 4 spatial dimensions');
    const intenArr = intensity_image !== null && intensity_image !== undefined ? asNDArray(intensity_image) : null;
    if (intenArr) {
      if ((intenArr.ndim !== ndim && intenArr.ndim !== ndim + 1)
          || lblArr.shape.some((n, d) => intenArr.shape[d] !== n) || intenArr.shape[ndim] === 0)
        throw new Error('intensity_image spatial shape must match label_image except for one trailing channel axis');
      if (intenArr.dtype === 'complex64' || intenArr.dtype === 'complex128')
        throw new Error('regionprops requires real intensities');
    }
    const sp = typeof options?.spacing === 'number' ? new Array<number>(ndim).fill(options.spacing)
      : normalizeSpacing(options?.spacing, ndim);
    if (sp.some((v) => typeof v !== 'number')) throw new Error('spacing must contain real numbers');
    const off = options?.offset == null ? new Array<number>(ndim).fill(0) : [...options.offset];
    if (off.length !== ndim || off.some((v) => typeof v !== 'number')) {
      throw new Error('Offset must have one real value per image dimension');
    }
    const extraProps = options?.extra_properties ?? EMPTY_EXTRA_PROPS;
    const cacheFlag = Boolean(cache);

    const stateHandle = callWasm(() =>
      withInputBuffer(mod, lblArr, (ptr, dt, sh) => mod.measure_regionprops_prepare(ptr, dt, sh))
    );
    const count = stateHandle.regionCount();
    if (!count) {
      stateHandle.delete();
      return [];
    }
    const stateHolder = { handle: stateHandle };
    if (regionStateRegistry) {
      regionStateRegistry.register(stateHolder, stateHandle);
    }
    const out: RegionProperties[] = new Array<RegionProperties>(count);
    if (typeof stateHandle.regionMeta === 'function') {
      const meta = readOutputArray(mod, stateHandle.regionMeta());
      const mData = meta.data as Float64Array;
      if (ndim === 2) {
        for (let i = 0; i < count; ++i) {
          const base = i * 5;
          const r0 = mData[base + 1];
          const c0 = mData[base + 2];
          const r1 = mData[base + 3];
          const c1 = mData[base + 4];
          out[i] = new RegionProperties(
            stateHolder, i, mData[base], [[r0, r1], [c0, c1]], [r0, c0, r1, c1],
            intenArr, cacheFlag, sp, off, extraProps,
          );
        }
      } else {
        const stride = 1 + 2 * ndim;
        for (let i = 0; i < count; ++i) {
          const base = i * stride;
          const sl = new Array<[number, number]>(ndim);
          const bb = new Array<number>(2 * ndim);
          for (let d = 0; d < ndim; ++d) {
            const s = mData[base + 1 + d];
            const e = mData[base + 1 + ndim + d];
            sl[d] = [s, e];
            bb[d] = s;
            bb[ndim + d] = e;
          }
          out[i] = new RegionProperties(
            stateHolder, i, mData[base], sl, bb, intenArr, cacheFlag, sp, off, extraProps,
          );
        }
      }
      return out;
    }
    for (let i = 0; i < count; ++i) {
      const lbl = stateHandle.regionLabel(i);
      const stVec = stateHandle.regionStart(i);
      const spVec = stateHandle.regionStop(i);
      const sl = new Array<[number, number]>(ndim);
      const bb = new Array<number>(2 * ndim);
      try {
        for (let d = 0; d < ndim; ++d) {
          const s = stVec.get(d);
          const e = spVec.get(d);
          sl[d] = [s, e];
          bb[d] = s;
          bb[ndim + d] = e;
        }
      } finally {
        stVec.delete();
        spVec.delete();
      }
      out[i] = new RegionProperties(
        stateHolder, i, lbl, sl, bb, intenArr, cacheFlag, sp, off, extraProps,
      );
    }
    return out;
  }

  function regionprops_table(
    label_image: ArrayInput,
    intensity_image: ArrayInput | null = null,
    properties: readonly string[] = ['label', 'bbox'],
    options?: {
      cache?: boolean;
      separator?: string;
      extra_properties?: Array<(mask: NDArray, intensity?: NDArray | null) => any> | null;
      spacing?: number | readonly number[] | null;
    },
  ): Record<string, NDArray | any[]> {
    const lblArr = asNDArray(label_image);
    const cache = options?.cache ?? true;
    const separator = options?.separator ?? '-';
    const extra_properties = options?.extra_properties ?? null;
    const spacing = options?.spacing ?? null;

    if (
      (intensity_image === null || intensity_image === undefined)
      && properties.length === 2 && properties[0] === 'label' && properties[1] === 'bbox'
      && cache && separator === '-' && !extra_properties && !spacing
      && lblArr.ndim === 2 && lblArr.dtype === 'int32'
    ) {
      const fast = callWasm(() =>
        withInputBuffer(mod, lblArr, (ptr, dt, sh) => {
          const res = mod.measure_regionprops_table_default(ptr, dt, sh);
          if (!res.ok) {
            res.labels.delete();
            res.bboxes.delete();
            return null;
          }
          const labels = readOutputArray(mod, res.labels);
          const bboxes = readOutputArray(mod, res.bboxes);
          return { labels, bboxes };
        })
      );
      if (fast) {
        const n = fast.labels.shape[0];
        const bData = fast.bboxes.data as Int32Array;
        const table: Record<string, NDArray> = { label: fast.labels };
        for (let k = 0; k < 4; ++k) {
          const col = new Int32Array(n);
          for (let i = 0; i < n; ++i) col[i] = bData[4 * i + k];
          table[`bbox-${k}`] = new NDArray(col, [n], 'int32');
        }
        return table;
      }
    }

    const intensity = intensity_image == null ? null : asNDArray(intensity_image);
    let regions = regionprops(lblArr, intensity, cache, { extra_properties, spacing });
    const propNames = [...properties];
    if (extra_properties) {
      for (const fn of extra_properties) {
        const name = fn.name || 'extra';
        if (!propNames.includes(name)) propNames.push(name);
      }
    }

    const table: Record<string, NDArray | unknown[]> = {};
    const n = regions.length;
    if (n === 0) {
      // Infer exactly the same scalar/tensor columns, including trailing
      // intensity channels and user properties, without emitting a row.
      const shape = new Array<number>(lblArr.ndim).fill(1);
      const probe = NDArray.ones(shape, 'int32');
      const weights = intensity ? NDArray.ones([...shape, ...intensity.shape.slice(lblArr.ndim)], intensity.dtype) : null;
      regions = regionprops(probe, weights, cache, { extra_properties, spacing });
    }

    for (const prop of propNames) {
      const vals: unknown[] = regions.map((r) => Reflect.get(r, prop));
      const first = vals[0];
      if (first == null || typeof first === 'function') throw new Error(`Unavailable region property: ${prop}`);
      if (vals.every((value): value is number => typeof value === 'number')) {
        const largest = vals[vals.length - 1];
        const dt = prop === 'label' && largest > 2147483647 ? (largest <= 4294967295 ? 'uint32' : 'float64')
          : prop === 'label' || prop === 'euler_number' || prop === 'num_pixels' ? 'int32' : 'float64';
        const buf = allocTypedArray(dt, n);
        for (let i = 0; i < n; ++i) buf[i] = vals[i];
        table[prop] = new NDArray(buf, [n], dt);
      } else if (prop === 'image' || prop === 'image_filled' || prop === 'image_convex'
          || prop === 'image_intensity' || prop === 'coords' || prop === 'coords_scaled' || prop === 'slice') {
        table[prop] = n ? vals : [];
      } else if (first instanceof NDArray && vals.every((value): value is NDArray => value instanceof NDArray
          && value.ndim === first.ndim && first.shape.every((size, d) => size === value.shape[d]))) {
        const size = first.size;
        for (let index = 0; index < size; ++index) {
          let key = prop;
          for (let d = 0; d < first.ndim; ++d)
            key += separator + Math.floor(index / first.strides[d]) % first.shape[d];
          const buf = allocTypedArray(first.dtype, n);
          for (let i = 0; i < n; ++i) buf[i] = vals[i].data[index];
          table[key] = new NDArray(buf, [n], first.dtype);
        }
      } else if (regionVector(first) && vals.every((v): v is ArrayLike<number> =>
        regionVector(v) && v.length === first.length)) {
        const dt = prop === 'bbox' ? 'int32' : 'float64';
        for (let c = 0; c < first.length; ++c) {
          const buf = allocTypedArray(dt, n);
          for (let i = 0; i < n; ++i) buf[i] = vals[i][c];
          table[`${prop}${separator}${c}`] = new NDArray(buf, [n], dt);
        }
      } else {
        table[prop] = n ? vals : [];
      }
    }
    return table;
  }

  function unpackUsacResult(res: { ok: boolean; model: any; inliers: any }): [NDArray, NDArray] {
    let modelRead = false;
    try {
      const model = readOutputArray(mod, res.model);
      modelRead = true;
      const inliers = readOutputArray(mod, res.inliers);
      return [model, inliers];
    } catch (err) {
      if (!modelRead) {
        try {
          res.inliers?.delete?.();
        } catch {
          // ignore cleanup failure
        }
      }
      throw err;
    }
  }

  function usac_homography(
    src: ArrayInput,
    dst: ArrayInput,
    threshold = 3.0,
    confidence = 0.99,
    max_iterations = 5000,
    method = 'magsac++',
    sampler = 'prosac',
    seed = 42,
  ): [NDArray, NDArray] {
    try {
      return withInputBuffer(mod, src, (sPtr, sDt, sSh) =>
        withInputBuffer(mod, dst, (dPtr, dDt, dSh) =>
          unpackUsacResult(
            mod.measure_usac_homography(
              sPtr, sDt, sSh, dPtr, dDt, dSh,
              threshold, confidence, max_iterations, method, sampler, seed,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function usac_fundamental(
    src: ArrayInput,
    dst: ArrayInput,
    threshold = 3.0,
    confidence = 0.99,
    max_iterations = 5000,
    method = 'magsac++',
    sampler = 'prosac',
    seed = 42,
  ): [NDArray, NDArray] {
    try {
      return withInputBuffer(mod, src, (sPtr, sDt, sSh) =>
        withInputBuffer(mod, dst, (dPtr, dDt, dSh) =>
          unpackUsacResult(
            mod.measure_usac_fundamental(
              sPtr, sDt, sSh, dPtr, dDt, dSh,
              threshold, confidence, max_iterations, method, sampler, seed,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function usac_essential(
    pts1: ArrayInput,
    pts2: ArrayInput,
    threshold = 3.0,
    confidence = 0.99,
    max_iterations = 5000,
    method = 'magsac++',
    sampler = 'prosac',
    seed = 42,
  ): [NDArray, NDArray] {
    try {
      return withInputBuffer(mod, pts1, (p1Ptr, p1Dt, p1Sh) =>
        withInputBuffer(mod, pts2, (p2Ptr, p2Dt, p2Sh) =>
          unpackUsacResult(
            mod.measure_usac_essential(
              p1Ptr, p1Dt, p1Sh, p2Ptr, p2Dt, p2Sh,
              threshold, confidence, max_iterations, method, sampler, seed,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function usac_affine(
    src: ArrayInput,
    dst: ArrayInput,
    threshold = 3.0,
    confidence = 0.99,
    max_iterations = 5000,
    method = 'magsac++',
    sampler = 'prosac',
    seed = 42,
  ): [NDArray, NDArray] {
    try {
      return withInputBuffer(mod, src, (sPtr, sDt, sSh) =>
        withInputBuffer(mod, dst, (dPtr, dDt, dSh) =>
          unpackUsacResult(
            mod.measure_usac_affine(
              sPtr, sDt, sSh, dPtr, dDt, dSh,
              threshold, confidence, max_iterations, method, sampler, seed,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function usac_plane(
    pts: ArrayInput,
    threshold = 3.0,
    confidence = 0.99,
    max_iterations = 5000,
    method = 'magsac++',
    sampler = 'prosac',
    seed = 42,
  ): [NDArray, NDArray] {
    try {
      return withInputBuffer(mod, pts, (pPtr, pDt, pSh) =>
        unpackUsacResult(
          mod.measure_usac_plane(
            pPtr, pDt, pSh, threshold, confidence, max_iterations, method, sampler, seed,
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function usac_line(
    pts: ArrayInput,
    threshold = 3.0,
    confidence = 0.99,
    max_iterations = 5000,
    method = 'magsac++',
    sampler = 'prosac',
    seed = 42,
  ): [NDArray, NDArray] {
    try {
      return withInputBuffer(mod, pts, (pPtr, pDt, pSh) =>
        unpackUsacResult(
          mod.measure_usac_line(
            pPtr, pDt, pSh, threshold, confidence, max_iterations, method, sampler, seed,
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function persistent_homology(
    image: ArrayInput,
    optionsOrMaxDim?: PersistentHomologyOptions | number | null,
    persistence_threshold = 0.0,
  ): PersistentHomologyResult {
    let maxDim: number | null | undefined = null;
    let thresh = persistence_threshold;
    if (isOptionsObject(optionsOrMaxDim)) {
      maxDim = optionsOrMaxDim.max_dim ?? null;
      thresh = Number(optionsOrMaxDim.persistence_threshold ?? 0.0);
    } else {
      maxDim = optionsOrMaxDim ?? null;
    }

    const maxDimInt = maxDim === null || maxDim === undefined ? -1 : Math.trunc(maxDim);
    if (maxDim !== null && maxDim !== undefined && (maxDimInt < 0 || maxDimInt > 16)) {
      throw new Error('persistent_homology: max_dim must be in [0, 16]');
    }

    return callWasm(() =>
      withInputBuffer(mod, image, (ptr, dt, sh) => {
        const res = mod.measure_persistent_homology(ptr, dt, sh, maxDimInt, thresh);
        const pairs = readOutputArray(mod, res.pairs);
        const offsets = readOutputArray(mod, res.offsets);
        const offData = offsets.data as Int32Array;
        const pairsData = pairs.data as Float64Array;
        const numDims = Math.max(0, offData.length - 1);
        const diagrams: NDArray[] = new Array(numDims);
        const out: PersistentHomologyResult = {
          pairs,
          offsets,
          diagrams,
          h0: new NDArray(new Float64Array(0), [0, 2], 'float64'),
        };
        for (let k = 0; k < numDims; ++k) {
          const start = offData[k];
          const end = offData[k + 1];
          const count = Math.max(0, end - start);
          const diag = new NDArray(pairsData.slice(start * 2, end * 2), [count, 2], 'float64');
          diagrams[k] = diag;
          out[`h${k}`] = diag;
        }
        return out;
      }),
    );
  }

  function betti_numbers(
    image: ArrayInput,
    _options?: Record<string, any>,
  ): number[] {
    return callWasm(() =>
      withInputBuffer(mod, image, (ptr, dt, sh) => {
        const arr = readOutputArray(mod, mod.measure_betti_numbers(ptr, dt, sh));
        return Array.from(arr.data as Int32Array);
      }),
    );
  }

  function radiomics_glrlm(
    image: ArrayInput,
    options: RadiomicsGlrlmOptions = {},
  ): RadiomicsGlrlmResult {
    const mask = options.mask ?? null;
    const levels = options.levels ?? 32;
    const rawDistances = options.distances;
    let distances: number[];
    if (rawDistances === undefined || rawDistances === null) {
      distances = [1];
    } else if (typeof rawDistances === 'number') {
      distances = [rawDistances];
    } else {
      distances = Array.from(rawDistances, (d) => Number(d));
      if (distances.length === 0) {
        throw new Error('distances cannot be empty');
      }
    }
    const hasMask = mask !== null && mask !== undefined;
    return callWasm(() => {
      const distVec = toVecDouble(mod, distances);
      try {
        return withInputBuffer(mod, image, (iPtr, iDt, iSh) =>
          withOptionalInputBuffer(mod, mask, (mPtr, mDt, mSh) => {
            const res = mod.measure_radiomics_glrlm(
              iPtr, iDt, iSh,
              mPtr, mDt, mSh,
              hasMask,
              levels | 0,
              distVec,
            );
            return {
              matrix: readOutputArray(mod, res.matrix),
              sre: res.sre,
              lre: res.lre,
              gln: res.gln,
              rln: res.rln,
              rp: res.rp,
            };
          }),
        );
      } finally {
        distVec.delete();
      }
    });
  }

  function radiomics_glszm(
    image: ArrayInput,
    options: RadiomicsGlszmOptions = {},
  ): RadiomicsGlszmResult {
    const mask = options.mask ?? null;
    const levels = options.levels ?? 32;
    const hasMask = mask !== null && mask !== undefined;
    return callWasm(() =>
      withInputBuffer(mod, image, (iPtr, iDt, iSh) =>
        withOptionalInputBuffer(mod, mask, (mPtr, mDt, mSh) => {
          const res = mod.measure_radiomics_glszm(
            iPtr, iDt, iSh,
            mPtr, mDt, mSh,
            hasMask,
            levels | 0,
          );
          return {
            matrix: readOutputArray(mod, res.matrix),
            sze: res.sze,
            lze: res.lze,
            gln: res.gln,
            zsn: res.zsn,
            zp: res.zp,
          };
        }),
      ),
    );
  }

  function radiomics_ngtdm(
    image: ArrayInput,
    options: RadiomicsNgtdmOptions = {},
  ): RadiomicsNgtdmResult {
    const mask = options.mask ?? null;
    const levels = options.levels ?? 32;
    const distance = options.distance ?? 1;
    const hasMask = mask !== null && mask !== undefined;
    return callWasm(() =>
      withInputBuffer(mod, image, (iPtr, iDt, iSh) =>
        withOptionalInputBuffer(mod, mask, (mPtr, mDt, mSh) => {
          const res = mod.measure_radiomics_ngtdm(
            iPtr, iDt, iSh,
            mPtr, mDt, mSh,
            hasMask,
            levels | 0,
            distance | 0,
          );
          return {
            s: readOutputArray(mod, res.s),
            p: readOutputArray(mod, res.p),
            coarseness: res.coarseness,
            contrast: res.contrast,
            busyness: res.busyness,
            complexity: res.complexity,
            strength: res.strength,
          };
        }),
      ),
    );
  }

  return {
    CircleModel,
    EllipseModel,
    LineModelND,
    RansacModelProtocol,
    approximate_polygon,
    betti_numbers,
    block_reduce,
    blur_effect,
    centroid,
    euler_number,
    find_contours,
    find_contours_hierarchy,
    grid_points_in_poly,
    inertia_tensor,
    inertia_tensor_eigvals,
    intersection_coeff,
    label,
    manders_coloc_coeff,
    manders_overlap_coeff,
    marching_cubes,
    mesh_surface_area,
    moments,
    moments_central,
    moments_coords,
    moments_coords_central,
    moments_hu,
    moments_normalized,
    pearson_corr_coeff,
    perimeter,
    perimeter_crofton,
    persistent_homology,
    points_in_poly,
    profile_line,
    radiomics_glrlm,
    radiomics_glszm,
    radiomics_ngtdm,
    ransac,
    regionprops,
    regionprops_table,
    shannon_entropy,
    subdivide_polygon,
    usac_affine,
    usac_essential,
    usac_fundamental,
    usac_homography,
    usac_line,
    usac_plane,
  };
}
