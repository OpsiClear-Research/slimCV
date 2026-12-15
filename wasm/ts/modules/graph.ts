import {
  NDArray,
  asNDArray,
  readOutputArray,
  toVecDouble,
  toVecInt,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
} from '../ndarray.js';
import { AnyTypedArray, DTypeName, SlimCVWasmModule } from '../types.js';

export type ArrayLikeInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

function pathCoordinates(pathArr: NDArray): number[][] {
  const rows = pathArr.shape[0];
  const cols = pathArr.shape[1];
  const raw = pathArr.data as Int32Array;
  const path: number[][] = new Array<number[]>(rows);
  if (cols === 2) {
    for (let i = 0; i < rows; ++i) {
      path[i] = [raw[2 * i], raw[2 * i + 1]];
    }
  } else {
    for (let i = 0; i < rows; ++i) {
      const pt = new Array<number>(cols);
      const base = i * cols;
      for (let j = 0; j < cols; ++j) pt[j] = raw[base + j];
      path[i] = pt;
    }
  }
  return path;
}

function toFStrides(shape: readonly number[]): number[] {
  const s = new Array<number>(shape.length);
  let stride = 1;
  for (let i = 0; i < shape.length; ++i) {
    s[i] = stride;
    stride *= shape[i];
  }
  return s;
}

function flatIndicesF(points: readonly number[][], shape: readonly number[]): number[] {
  const ndim = shape.length;
  const strides = toFStrides(shape);
  const out: number[] = [];
  for (const pt of points) {
    if (!Array.isArray(pt) || pt.length !== ndim) {
      throw new Error(`Expected coordinate of length ${ndim}`);
    }
    let idx = 0;
    for (let d = 0; d < ndim; ++d) {
      let c = Math.trunc(Number(pt[d]));
      if (c < 0) c += shape[d];
      if (c < 0 || c >= shape[d]) {
        throw new Error(`Coordinate [${pt.join(', ')}] out of bounds for shape [${shape.join(', ')}]`);
      }
      idx += c * strides[d];
    }
    out.push(idx);
  }
  return out;
}

function unravelIndex(flat: number, shape: readonly number[]): number[] {
  const out = new Array<number>(shape.length);
  let rem = flat;
  for (let i = shape.length - 1; i >= 0; --i) {
    out[i] = rem % shape[i];
    rem = Math.floor(rem / shape[i]);
  }
  return out;
}

function getArrayMinMax(arr: NDArray): { min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;
  const data = arr.data as any;
  for (let i = 0; i < arr.size; ++i) {
    const v = Number(data[i]);
    if (v < min) min = v;
    if (v > max) max = v;
  }
  return { min, max };
}

const vecIntPools = new WeakMap<SlimCVWasmModule, any[][]>();

function acquireVecInt(mod: SlimCVWasmModule, arr: readonly number[]): { vec: any; len: number; pooled: boolean } {
  const len = arr.length;
  if (len <= 9) {
    let pool = vecIntPools.get(mod);
    if (!pool) {
      pool = Array.from({ length: 10 }, () => []);
      vecIntPools.set(mod, pool);
    }
    const stack = pool[len];
    let vec: any;
    if (stack.length > 0) {
      vec = stack.pop();
    } else {
      vec = new mod.VectorInt();
      if (len > 0) vec.resize(len, 0);
    }
    for (let i = 0; i < len; ++i) vec.set(i, arr[i] | 0);
    return { vec, len, pooled: true };
  }
  return { vec: toVecInt(mod, arr), len, pooled: false };
}

function releaseVecInt(mod: SlimCVWasmModule, len: number, vec: any, pooled: boolean): void {
  if (pooled) {
    const pool = vecIntPools.get(mod);
    if (pool && pool[len].length < 8) {
      pool[len].push(vec);
      return;
    }
  }
  vec.delete();
}

const connectivityCache = new Map<string, { offsetsFlat: number[]; lengths: number[]; numOffsets: number }>();

function getConnectivityOffsets(
  mod: SlimCVWasmModule,
  ndim: number,
  connectivity: number,
  ordered = false,
  spacing: number[] | null = null,
): { offsetsFlat: number[]; lengths: number[]; numOffsets: number } {
  const cacheKey = spacing === null ? `${ndim}:${connectivity}:${ordered ? 1 : 0}` : '';
  if (cacheKey) {
    const cached = connectivityCache.get(cacheKey);
    if (cached) return cached;
  }
  const rawArr = readOutputArray(mod, mod.graph_lattice_offsets(ndim, connectivity));
  const numOffsets = rawArr.shape[0];
  const raw = rawArr.data as Int32Array;
  const vectors: number[][] = [];
  for (let i = 0; i < numOffsets; ++i) {
    const v: number[] = [];
    for (let d = 0; d < ndim; ++d) v.push(raw[i * ndim + d]);
    vectors.push(v);
  }
  const lengths = vectors.map((v) => {
    let sq = 0;
    for (let d = 0; d < ndim; ++d) {
      const s = spacing ? (spacing.length === 1 ? spacing[0] : spacing[d]) : 1;
      const val = v[d] * s;
      sq += val * val;
    }
    return Math.sqrt(sq);
  });

  let result: { offsetsFlat: number[]; lengths: number[]; numOffsets: number };
  if (ordered) {
    const indices = vectors.map((_, i) => i);
    if (spacing) {
      indices.sort((a, b) => lengths[a] - lengths[b] || a - b);
    } else {
      indices.sort((a, b) => {
        const sa = vectors[a].reduce((acc, x) => acc + x * x, 0);
        const sb = vectors[b].reduce((acc, x) => acc + x * x, 0);
        return sa - sb || a - b;
      });
    }
    const sortedOffsets: number[] = [];
    const sortedLengths: number[] = [];
    for (const idx of indices) {
      sortedOffsets.push(...vectors[idx]);
      sortedLengths.push(lengths[idx]);
    }
    result = { offsetsFlat: sortedOffsets, lengths: sortedLengths, numOffsets };
  } else {
    const offsetsFlat: number[] = [];
    for (const v of vectors) offsetsFlat.push(...v);
    result = { offsetsFlat, lengths, numOffsets };
  }
  if (cacheKey) connectivityCache.set(cacheKey, result);
  return result;
}

export interface CSRGraph {
  data: Float64Array;
  indices: Int32Array;
  indptr: Int32Array;
  shape: [number, number];
  nnz: number;
  format: 'csr';
  dtype: 'float64';
  toArray(): NDArray;
}

function makeCSRGraph(data: Float64Array, indices: Int32Array, indptr: Int32Array, n: number): CSRGraph {
  return {
    data,
    indices,
    indptr,
    shape: [n, n],
    nnz: data.length,
    format: 'csr',
    dtype: 'float64',
    toArray(): NDArray {
      const out = NDArray.zeros([n, n], 'float64');
      const buf = out.data as Float64Array;
      for (let r = 0; r < n; ++r) {
        for (let k = indptr[r]; k < indptr[r + 1]; ++k) {
          buf[r * n + indices[k]] += data[k];
        }
      }
      return out;
    },
  };
}

class MinHeap<T> {
  private data: T[] = [];
  constructor(private readonly cmp: (a: T, b: T) => number) {}
  get size(): number {
    return this.data.length;
  }
  peek(): T | undefined {
    return this.data[0];
  }
  push(item: T): void {
    this.data.push(item);
    let i = this.data.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.cmp(this.data[i], this.data[p]) >= 0) break;
      const tmp = this.data[i];
      this.data[i] = this.data[p];
      this.data[p] = tmp;
      i = p;
    }
  }
  pop(): T | undefined {
    const top = this.data[0];
    const last = this.data.pop();
    if (this.data.length > 0 && last !== undefined) {
      this.data[0] = last;
      let i = 0;
      const n = this.data.length;
      while (true) {
        let best = i;
        const l = 2 * i + 1;
        const r = 2 * i + 2;
        if (l < n && this.cmp(this.data[l], this.data[best]) < 0) best = l;
        if (r < n && this.cmp(this.data[r], this.data[best]) < 0) best = r;
        if (best === i) break;
        const tmp = this.data[i];
        this.data[i] = this.data[best];
        this.data[best] = tmp;
        i = best;
      }
    }
    return top;
  }
}

export function createGraphModule(mod: SlimCVWasmModule) {
  class MCP {
    static _mode = 0;
    _shape: number[];
    _costs: NDArray;
    _offsets: NDArray;
    _initialOffsets: NDArray;
    _lengths: number[];
    _distance: NDArray | null = null;
    _predecessor: NDArray | null = null;
    _starts: number[] | null = null;
    _pending: number[] = [];
    _ready = false;

    constructor(
      costs: ArrayLikeInput,
      offsets: ArrayLikeInput | { offsets?: ArrayLikeInput | null; fully_connected?: boolean; sampling?: number[] | null } | null = null,
      fully_connected = true,
      sampling: number[] | null = null,
    ) {
      if (
        offsets !== null &&
        typeof offsets === 'object' &&
        !Array.isArray(offsets) &&
        !(offsets instanceof NDArray) &&
        !ArrayBuffer.isView(offsets)
      ) {
        const opts = offsets as { offsets?: ArrayLikeInput | null; fully_connected?: boolean; sampling?: number[] | null };
        offsets = opts.offsets ?? null;
        if (opts.fully_connected !== undefined) fully_connected = opts.fully_connected;
        if (opts.sampling !== undefined) sampling = opts.sampling;
      }

      const arr = asNDArray(costs);
      if (arr.ndim < 1 || arr.ndim > 9 || arr.size === 0) {
        throw new Error('MCP requires a non-empty 1D..9D costs array');
      }
      this._shape = [...arr.shape];
      this._costs = arr.dtype === 'float64' ? arr.copy() : arr.astype('float64');

      if (sampling !== null) {
        if (!Array.isArray(sampling) || sampling.length !== arr.ndim) {
          throw new Error('Need one sampling element per dimension.');
        }
        for (const s of sampling) {
          if (!Number.isFinite(s)) throw new Error('sampling must be finite');
        }
      }

      const ndim = arr.ndim;
      let movesArr: NDArray;
      if (offsets === null || offsets === undefined) {
        const conn = fully_connected ? ndim : 1;
        const { offsetsFlat, numOffsets } = getConnectivityOffsets(mod, ndim, conn, false);
        const buf = new Int8Array(numOffsets * ndim);
        for (let i = 0; i < offsetsFlat.length; ++i) buf[i] = offsetsFlat[i];
        movesArr = new NDArray(buf, [numOffsets, ndim], 'int8');
      } else {
        const rawMoves = asNDArray(offsets);
        if (rawMoves.ndim !== 2 || rawMoves.shape[1] !== ndim || rawMoves.shape[0] === 0) {
          throw new Error('offsets must have shape (N, ndim)');
        }
        movesArr = rawMoves.astype('int8');
      }

      const mode = (this.constructor as typeof MCP)._mode;
      const moveData = movesArr.data as Int8Array;
      if (mode === 1) {
        for (let i = 0; i < moveData.length; ++i) {
          if (Math.abs(moveData[i]) > 1) {
            throw new Error('all offset components must be 0, 1, or -1');
          }
        }
      }

      this._offsets = movesArr;
      this._initialOffsets = movesArr.copy();
      this._lengths = new Array<number>(movesArr.shape[0]);
      for (let i = 0; i < movesArr.shape[0]; ++i) {
        let sq = 0;
        for (let d = 0; d < ndim; ++d) {
          const sp = sampling ? sampling[d] : 1.0;
          const v = moveData[i * ndim + d] * sp;
          sq += v * v;
        }
        this._lengths[i] = Math.sqrt(sq);
      }
    }

    get offsets(): NDArray {
      return this._offsets;
    }

    set offsets(value: ArrayLikeInput) {
      const arr = asNDArray(value);
      if (arr.ndim !== 2 || arr.shape[1] !== this._shape.length) {
        throw new Error('expected a two-dimensional signed byte buffer matching ndim');
      }
      this._offsets = arr.astype('int8');
    }

    goal_reached(index: number, cumcost: number): number {
      void index;
      void cumcost;
      return 0;
    }

    find_costs(
      starts: number[][],
      ends: number[][] | { ends?: number[][] | null; find_all_ends?: boolean; max_coverage?: number; max_step_cost?: number | null } | null = null,
      find_all_ends = true,
      max_coverage = 1.0,
      max_cumulative_cost?: number,
      max_cost?: number,
      options?: { max_step_cost?: number | null },
    ): [NDArray, NDArray] {
      void max_cumulative_cost;
      void max_cost;
      let max_step_cost: number | null = options?.max_step_cost ?? null;
      if (ends !== null && !Array.isArray(ends) && typeof ends === 'object') {
        const opts = ends;
        ends = opts.ends ?? null;
        if (opts.find_all_ends !== undefined) find_all_ends = opts.find_all_ends;
        if (opts.max_coverage !== undefined) max_coverage = opts.max_coverage;
        if (opts.max_step_cost !== undefined) max_step_cost = opts.max_step_cost;
      }

      if (!Array.isArray(starts) || starts.length === 0) {
        throw new Error('no valid start points to start frontpropagation');
      }
      const flatStarts = flatIndicesF(starts, this._shape);
      const flatEnds = ends === null || ends === undefined ? [] : flatIndicesF(ends, this._shape);
      const maxVisits = Math.floor(max_coverage * this._costs.size);
      const stepCost = max_step_cost === null || max_step_cost === undefined ? Infinity : Number(max_step_cost);

      this._starts = flatStarts;
      this._ready = false;

      const callbacks: Record<string, Function | null> = {
        goal: this.goal_reached !== MCP.prototype.goal_reached ? (idx: number, cost: number) => this.goal_reached(idx, cost) : null,
        travel:
          this instanceof MCP_Flexible && this.travel_cost !== MCP_Flexible.prototype.travel_cost
            ? (o: number, n: number, l: number) => this.travel_cost(o, n, l)
            : null,
        examine:
          this instanceof MCP_Flexible && this.examine_neighbor !== MCP_Flexible.prototype.examine_neighbor
            ? (a: number, b: number, l: number) => this.examine_neighbor(a, b, l)
            : null,
        update:
          this instanceof MCP_Flexible && this.update_node !== MCP_Flexible.prototype.update_node
            ? (a: number, b: number, l: number) => this.update_node(a, b, l)
            : null,
        connect:
          this instanceof MCP_Connect && this.create_connection !== MCP_Connect.prototype.create_connection
            ? (id1: number, id2: number, tb1: number[], tb2: number[], c1: number, c2: number) =>
                this.create_connection(id1, id2, tb1, tb2, c1, c2)
            : null,
      };
      const hasAnyCallback = Object.values(callbacks).some((fn) => fn !== null);

      const ndim = this._shape.length;
      const initData = this._initialOffsets.data as Int8Array;
      const offsetsFlat: number[] = [];
      for (let i = 0; i < initData.length; ++i) offsetsFlat.push(initData[i]);

      const shapeVec = toVecInt(mod, this._shape);
      const offsetsVec = toVecInt(mod, offsetsFlat);
      const lengthsVec = toVecDouble(mod, this._lengths);
      const startsVec = toVecInt(mod, flatStarts);
      const endsVec = toVecInt(mod, flatEnds);
      const pendingVec = toVecInt(mod, this._pending);
      let grid: any = null;
      try {
        grid = new mod.graph_Grid(shapeVec, offsetsVec, ndim, lengthsVec, false);
        const mode = (this.constructor as typeof MCP)._mode;
        const res = withInputBuffer(mod, this._costs, (ptr, dt, sh) =>
          grid.solve(
            ptr,
            dt,
            sh,
            startsVec,
            endsVec,
            mode,
            Boolean(find_all_ends),
            ends !== null && ends !== undefined,
            maxVisits,
            stepCost,
            hasAnyCallback ? callbacks : null,
            pendingVec,
          ),
        );
        try {
          this._distance = readOutputArray(mod, res.distance);
          this._predecessor = readOutputArray(mod, res.predecessor);
          const nextPending: number[] = [];
          const pVec = res.pending;
          try {
            for (let i = 0; i < pVec.size(); ++i) nextPending.push(pVec.get(i));
          } finally {
            pVec.delete();
          }
          this._pending = nextPending;
          this._ready = true;
          return [this._distance, this._predecessor];
        } catch (err) {
          throw translateWasmError(mod, err);
        }
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        if (grid) grid.delete();
        pendingVec.delete();
        endsVec.delete();
        startsVec.delete();
        lengthsVec.delete();
        offsetsVec.delete();
        shapeVec.delete();
      }
    }

    traceback(end: readonly number[]): number[][] {
      if (!this._ready || !this._distance || !this._predecessor) {
        throw new Error('find_costs() must be run before traceback()');
      }
      const ndim = this._shape.length;
      if (end.length !== ndim) {
        throw new Error('the specified end point must be within the costs array');
      }
      const cur = new Array<number>(ndim);
      for (let d = 0; d < ndim; ++d) {
        let v = Math.trunc(Number(end[d]));
        if (v < 0) v += this._shape[d];
        if (v < 0 || v >= this._shape[d]) {
          throw new Error('the specified end point must be within the costs array');
        }
        cur[d] = v;
      }
      const strides = this._distance.strides;
      const flat = (pos: readonly number[]): number => {
        let idx = 0;
        for (let d = 0; d < ndim; ++d) idx += pos[d] * strides[d];
        return idx;
      };
      const distData = this._distance.data as Float64Array;
      const predData = this._predecessor.data as Int16Array;
      const endFlat = flat(cur);
      if (distData[endFlat] === Infinity) {
        throw new Error('no minimum-cost path was found to the specified end point');
      }
      const initOff = this._initialOffsets.data as Int8Array;
      const curOff = this._offsets.data as Int8Array;
      const numOff = this._initialOffsets.shape[0];
      const maxSteps = this._distance.size;
      const path: number[][] = [];
      let pos = [...cur];
      for (let step = 0; step < maxSteps; ++step) {
        path.push([...pos]);
        const move = predData[flat(pos)];
        if (move === -1) {
          path.reverse();
          break;
        }
        if (move < 0 || move >= numOff) {
          throw new Error('invalid traceback offsets');
        }
        for (let d = 0; d < ndim; ++d) {
          pos[d] -= initOff[move * ndim + d];
        }
      }
      // If user mutated this.offsets, adjust coordinates using this._offsets
      let sameOffsets = this._offsets.size === this._initialOffsets.size;
      if (sameOffsets) {
        for (let i = 0; i < initOff.length; ++i) {
          if (initOff[i] !== curOff[i]) {
            sameOffsets = false;
            break;
          }
        }
      }
      if (!sameOffsets) {
        if (this._offsets.shape[0] !== this._initialOffsets.shape[0]) {
          throw new Error('invalid traceback offsets');
        }
        const adjusted: number[][] = [[...path[path.length - 1]]];
        for (let i = path.length - 1; i >= 1; --i) {
          const move = predData[flat(path[i])];
          const prev = adjusted[adjusted.length - 1];
          const nextPt = new Array<number>(ndim);
          for (let d = 0; d < ndim; ++d) {
            nextPt[d] = prev[d] - curOff[move * ndim + d];
          }
          adjusted.push(nextPt);
        }
        adjusted.reverse();
        return adjusted;
      }
      return path;
    }
  }

  class MCP_Connect extends MCP {
    static _mode = 2;
    create_connection(
      id1: number,
      id2: number,
      tb1: number[],
      tb2: number[],
      cost1: number,
      cost2: number,
    ): void {
      void id1;
      void id2;
      void tb1;
      void tb2;
      void cost1;
      void cost2;
    }
  }

  class MCP_Flexible extends MCP {
    static _mode = 0;
    travel_cost(old_cost: number, new_cost: number, offset_length: number): number {
      void old_cost;
      void offset_length;
      return Number(new_cost);
    }
    examine_neighbor(index: number, new_index: number, offset_length: number): void {
      void index;
      void new_index;
      void offset_length;
    }
    update_node(index: number, new_index: number, offset_length: number): void {
      void index;
      void new_index;
      void offset_length;
    }
  }

  class MCP_Geometric extends MCP {
    static _mode = 1;
  }

  function route_through_array(
    array: ArrayLikeInput,
    start: readonly number[],
    end: readonly number[],
    fully_connected: boolean | { fully_connected?: boolean; geometric?: boolean } = true,
    geometric = true,
  ): [number[][], number] {
    let fc = true;
    let geom = geometric;
    if (fully_connected !== null && typeof fully_connected === 'object') {
      fc = fully_connected.fully_connected ?? true;
      geom = fully_connected.geometric ?? true;
    } else {
      fc = Boolean(fully_connected);
    }
    const startHandle = acquireVecInt(mod, start);
    const endHandle = acquireVecInt(mod, end);
    try {
      const res = withInputBuffer(mod, array, (ptr, dt, sh) =>
        mod.graph_route_through_array(ptr, dt, sh, startHandle.vec, endHandle.vec, fc, Boolean(geom)),
      );
      const pathArr = readOutputArray(mod, res.path);
      return [pathCoordinates(pathArr), res.cost];
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      releaseVecInt(mod, endHandle.len, endHandle.vec, endHandle.pooled);
      releaseVecInt(mod, startHandle.len, startHandle.vec, startHandle.pooled);
    }
  }

  function shortest_path(
    arr: ArrayLikeInput,
    reach = 1,
    axis = -1,
    output_indexlist = false,
  ): [number[][] | NDArray, number] {
    try {
      const res = withInputBuffer(mod, arr, (ptr, dt, sh) =>
        mod.graph_shortest_path(ptr, dt, sh, reach | 0, axis | 0, Boolean(output_indexlist)),
      );
      const pathArr = readOutputArray(mod, res.path);
      if (output_indexlist) {
        return [pathCoordinates(pathArr), res.cost];
      }
      return [pathArr, res.cost];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function pixel_graph(
    image: ArrayLikeInput,
    options: {
      mask?: ArrayLikeInput | null;
      edge_function?: ((src: Float64Array, dst: Float64Array, distances: Float64Array) => Float64Array | number[]) | null;
      connectivity?: number;
      spacing?: number[] | number | null;
      sparse_type?: 'matrix' | 'array';
    } = {},
  ): [CSRGraph, NDArray] {
    const arr = asNDArray(image);
    const ndim = arr.ndim;
    const connectivity = Math.max(1, Math.min(options.connectivity ?? 1, ndim));
    const edgeFn = options.edge_function ?? null;
    const ordered = edgeFn !== null;
    const spacingArr =
      options.spacing === null || options.spacing === undefined
        ? null
        : Array.isArray(options.spacing)
          ? options.spacing
          : [Number(options.spacing)];

    const { offsetsFlat, lengths } = getConnectivityOffsets(mod, ndim, connectivity, ordered, spacingArr);
    const offsetsVec = toVecInt(mod, offsetsFlat);
    const lengthsVec = toVecDouble(mod, lengths);

    try {
      const res = withInputBuffer(mod, arr, (imgPtr, imgDt, imgSh) =>
        withOptionalInputBuffer(mod, options.mask ?? null, (maskPtr, maskDt, maskSh) =>
          mod.graph_pixel_graph(imgPtr, imgDt, imgSh, maskPtr, maskDt, maskSh, offsetsVec, lengthsVec, !ordered),
        ),
      );
      const nodesArr = readOutputArray(mod, res.nodes);
      const indptrArr = readOutputArray(mod, res.indptr);
      const indicesArr = readOutputArray(mod, res.indices);
      const weightsArr = readOutputArray(mod, res.weights);
      const distancesArr = readOutputArray(mod, res.distances);

      const nNodes = nodesArr.size;
      const indptr = indptrArr.data as Int32Array;
      const indices = indicesArr.data as Int32Array;
      let weights = weightsArr.data as Float64Array;

      if (ordered && edgeFn) {
        const nodes = nodesArr.data as Int32Array;
        const distances = distancesArr.data as Float64Array;
        const nEdges = indices.length;
        const srcVals = new Float64Array(nEdges);
        const dstVals = new Float64Array(nEdges);
        const rawImg = arr.data as any;
        for (let u = 0; u < nNodes; ++u) {
          const uVal = Number(rawImg[nodes[u]]);
          for (let k = indptr[u]; k < indptr[u + 1]; ++k) {
            srcVals[k] = uVal;
            dstVals[k] = Number(rawImg[nodes[indices[k]]]);
          }
        }
        const computed = edgeFn(srcVals, dstVals, distances);
        weights = computed instanceof Float64Array ? computed : Float64Array.from(computed);
      }

      return [makeCSRGraph(weights, indices, indptr, nNodes), nodesArr];
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      lengthsVec.delete();
      offsetsVec.delete();
    }
  }

  function defaultMinWeight(graph: RAG, src: number, dst: number, n: number): Record<string, any> {
    const wSrc = graph._adj.get(src)?.get(n)?.weight;
    const wDst = graph._adj.get(dst)?.get(n)?.weight;
    const vals: number[] = [];
    if (wSrc !== undefined) vals.push(wSrc);
    if (wDst !== undefined) vals.push(wDst);
    return { weight: vals.length ? Math.min(...vals) : 0 };
  }

  class RAG {
    _node = new Map<number, Record<string, any>>();
    _adj = new Map<number, Map<number, Record<string, any>>>();
    graph: Record<string, any> = {};
    max_id = 0;
    nodes: any;

    constructor(
      label_image: ArrayLikeInput | null = null,
      connectivity = 1,
      data: Record<string, any> | null = null,
      attr: Record<string, any> = {},
    ) {
      Object.assign(this.graph, attr);

      const self = this;
      const nodesFn = function (withData = false): Array<number | [number, Record<string, any>]> {
        const out: Array<number | [number, Record<string, any>]> = [];
        for (const [k, v] of self._node.entries()) {
          out.push(withData ? [k, v] : k);
        }
        return out;
      };
      this.nodes = new Proxy(nodesFn, {
        get(target, prop) {
          if (prop === Symbol.iterator) {
            return () => self._node.keys();
          }
          if (prop === 'size' || prop === 'length') {
            return self._node.size;
          }
          if (prop === 'get') return (k: number) => self._node.get(k);
          if (prop === 'has') return (k: number) => self._node.has(k);
          if (prop === 'keys') return () => self._node.keys();
          if (prop === 'entries') return () => self._node.entries();
          if (typeof prop === 'string' && /^-?\d+$/.test(prop)) {
            return self._node.get(Number(prop));
          }
          return (target as any)[prop];
        },
      });

      if (data && typeof data === 'object') {
        for (const [uStr, nbrs] of Object.entries(data)) {
          const u = Number(uStr);
          if (nbrs && typeof nbrs === 'object') {
            for (const [vStr, eAttrs] of Object.entries(nbrs)) {
              this.add_edge(u, Number(vStr), eAttrs as Record<string, any>);
            }
          }
        }
      }

      if (label_image !== null && label_image !== undefined) {
        const arr = asNDArray(label_image);
        const conn = Math.max(1, Math.min(connectivity | 0, arr.ndim));
        const edgesArr = withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.graph_rag_adjacency(ptr, dt, sh, conn)),
        );
        const pairs = edgesArr.data as Float64Array;
        for (let i = 0; i < edgesArr.shape[0]; ++i) {
          const a = pairs[2 * i];
          const b = pairs[2 * i + 1];
          if (!this.has_edge(a, b)) {
            this.add_edge(a, b);
          }
        }
      }
    }

    [Symbol.iterator](): IterableIterator<number> {
      return this._node.keys();
    }

    get adj(): Map<number, Map<number, Record<string, any>>> {
      return this._adj;
    }

    number_of_nodes(): number {
      return this._node.size;
    }

    number_of_edges(): number {
      let count = 0;
      for (const [u, nbrs] of this._adj.entries()) {
        for (const v of nbrs.keys()) {
          if (u <= v) ++count;
        }
      }
      return count;
    }

    has_node(n: number): boolean {
      return this._node.has(n);
    }

    has_edge(u: number, v: number): boolean {
      return this._adj.get(u)?.has(v) ?? false;
    }

    neighbors(n: number): number[] {
      const nbrs = this._adj.get(n);
      return nbrs ? Array.from(nbrs.keys()) : [];
    }

    edges(data = false): Array<[number, number] | [number, number, Record<string, any>]> {
      const out: Array<[number, number] | [number, number, Record<string, any>]> = [];
      const seen = new Set<string>();
      for (const [u, nbrs] of this._adj.entries()) {
        for (const [v, attrs] of nbrs.entries()) {
          const lo = Math.min(u, v);
          const hi = Math.max(u, v);
          const key = `${lo}:${hi}`;
          if (!seen.has(key)) {
            seen.add(key);
            out.push(data ? [u, v, attrs] : [u, v]);
          }
        }
      }
      return out;
    }

    add_node(n: number, attr_dict: Record<string, any> | null = null, attr: Record<string, any> = {}): void {
      let cur = this._node.get(n);
      if (!cur) {
        cur = {};
        this._node.set(n, cur);
        this._adj.set(n, new Map());
      }
      if (attr_dict) Object.assign(cur, attr_dict);
      Object.assign(cur, attr);
      if (n > this.max_id) this.max_id = n;
    }

    _add_node_silent(n: number): void {
      if (!this._node.has(n)) {
        this._node.set(n, {});
        this._adj.set(n, new Map());
      }
    }

    add_edge(u: number, v: number, attr_dict: Record<string, any> | null = null, attr: Record<string, any> = {}): void {
      if (!this._node.has(u)) {
        this._node.set(u, {});
        this._adj.set(u, new Map());
      }
      if (!this._node.has(v)) {
        this._node.set(v, {});
        this._adj.set(v, new Map());
      }
      const uAdj = this._adj.get(u)!;
      const vAdj = this._adj.get(v)!;
      let shared = uAdj.get(v);
      if (!shared) {
        shared = {};
        uAdj.set(v, shared);
        vAdj.set(u, shared);
      }
      if (attr_dict) Object.assign(shared, attr_dict);
      Object.assign(shared, attr);
      if (u > this.max_id) this.max_id = u;
      if (v > this.max_id) this.max_id = v;
    }

    remove_node(n: number): void {
      const nbrs = this._adj.get(n);
      if (!nbrs) throw new Error(`The node ${n} is not in the graph.`);
      for (const v of Array.from(nbrs.keys())) {
        if (v !== n) this._adj.get(v)?.delete(n);
      }
      this._adj.delete(n);
      this._node.delete(n);
    }

    remove_edge(u: number, v: number): void {
      const uAdj = this._adj.get(u);
      if (!uAdj || !uAdj.has(v)) throw new Error(`The edge ${u}-${v} is not in the graph`);
      uAdj.delete(v);
      if (u !== v) this._adj.get(v)?.delete(u);
    }

    remove_edges_from(ebunch: Iterable<[number, number]>): void {
      for (const [u, v] of ebunch) {
        const uAdj = this._adj.get(u);
        if (uAdj && uAdj.has(v)) {
          uAdj.delete(v);
          if (u !== v) this._adj.get(v)?.delete(u);
        }
      }
    }

    merge_nodes(
      src: number,
      dst: number,
      weight_func: ((g: RAG, src: number, dst: number, n: number, ...args: any[]) => Record<string, any>) = defaultMinWeight,
      in_place = true,
      extra_arguments: any[] = [],
      extra_keywords: Record<string, any> | null = null,
    ): number {
      const nbrSet = new Set<number>();
      for (const n of this.neighbors(src)) {
        if (n !== src && n !== dst) nbrSet.add(n);
      }
      for (const n of this.neighbors(dst)) {
        if (n !== src && n !== dst) nbrSet.add(n);
      }
      let newNode = dst;
      if (!in_place) {
        newNode = this.next_id();
        this.add_node(newNode);
      }
      for (const neighbor of nbrSet) {
        const attrs =
          extra_keywords && Object.keys(extra_keywords).length > 0
            ? weight_func(this, src, dst, neighbor, ...extra_arguments, extra_keywords)
            : weight_func(this, src, dst, neighbor, ...extra_arguments);
        this.add_edge(neighbor, newNode, attrs);
      }
      const srcLabels = this._node.get(src)?.labels ?? [];
      const dstLabels = this._node.get(dst)?.labels ?? [];
      this._node.get(newNode)!.labels = [...srcLabels, ...dstLabels];
      this.remove_node(src);
      if (!in_place) {
        this.remove_node(dst);
      }
      return newNode;
    }

    copy(): RAG {
      const g = new RAG();
      Object.assign(g.graph, this.graph);
      for (const [n, attrs] of this._node.entries()) {
        const cloned: Record<string, any> = { ...attrs };
        if (Array.isArray(cloned.labels)) cloned.labels = [...cloned.labels];
        if (cloned['total color'] instanceof Float64Array) cloned['total color'] = new Float64Array(cloned['total color']);
        if (cloned['mean color'] instanceof Float64Array) cloned['mean color'] = new Float64Array(cloned['mean color']);
        g._node.set(n, cloned);
        g._adj.set(n, new Map());
      }
      for (const [u, nbrs] of this._adj.entries()) {
        for (const [v, attrs] of nbrs.entries()) {
          if (!g._adj.get(u)!.has(v)) {
            const cloned = { ...attrs };
            g._adj.get(u)!.set(v, cloned);
            g._adj.get(v)!.set(u, cloned);
          }
        }
      }
      g.max_id = this.max_id;
      return g;
    }

    fresh_copy(): RAG {
      return new RAG();
    }

    next_id(): number {
      return this.max_id + 1;
    }

    subgraph(nodes: Iterable<number>): RAG {
      const keep = new Set<number>(nodes);
      const sub = new RAG();
      for (const n of keep) {
        if (this._node.has(n)) {
          sub.add_node(n, { ...this._node.get(n)! });
        }
      }
      for (const u of keep) {
        const nbrs = this._adj.get(u);
        if (!nbrs) continue;
        for (const [v, attrs] of nbrs.entries()) {
          if (keep.has(v) && u <= v) {
            sub.add_edge(u, v, { ...attrs });
          }
        }
      }
      return sub;
    }
  }

  function rag_mean_color(
    image: ArrayLikeInput,
    labels: ArrayLikeInput,
    connectivity = 2,
    mode: 'distance' | 'similarity' = 'distance',
    sigma = 255.0,
  ): RAG {
    const imgArr = asNDArray(image);
    const lblArr = asNDArray(labels);
    if (lblArr.ndim < 1 || lblArr.ndim > 3) {
      throw new Error('rag_mean_color requires 1D..3D labels');
    }
    const expectedImgShape = [...lblArr.shape, 3];
    if (imgArr.ndim !== expectedImgShape.length || imgArr.shape.some((d, i) => d !== expectedImgShape[i])) {
      throw new Error('image shape must match labels.shape + (3,)');
    }
    if (mode !== 'distance' && mode !== 'similarity') {
      throw new Error(`The mode '${mode}' is not recognised`);
    }
    const { min, max } = getArrayMinMax(lblArr);
    if (min < 0) throw new Error('Negative labels are not supported');
    const slots = Math.trunc(max) + 1;

    const conn = Math.max(1, Math.min(connectivity | 0, lblArr.ndim));
    const rag = new RAG();

    const edgesArr = withInputBuffer(mod, lblArr, (ptr, dt, sh) =>
      readOutputArray(mod, mod.graph_rag_adjacency(ptr, dt, sh, conn)),
    );
    const edgeData = edgesArr.data as Float64Array;
    for (let i = 0; i < edgesArr.shape[0]; ++i) {
      rag.add_edge(edgeData[2 * i], edgeData[2 * i + 1]);
    }

    const colRes = withInputBuffer(mod, lblArr, (lPtr, lDt, lSh) =>
      withInputBuffer(mod, imgArr, (rPtr, rDt, rSh) =>
        mod.graph_rag_region_colors(lPtr, lDt, lSh, rPtr, rDt, rSh, slots),
      ),
    );
    const resLabels = readOutputArray(mod, colRes.labels);
    const resCounts = readOutputArray(mod, colRes.counts);
    const resTotals = readOutputArray(mod, colRes.totals);

    const lBuf = resLabels.data as Float64Array;
    const cBuf = resCounts.data as Float64Array;
    const tBuf = resTotals.data as Float64Array;
    for (let i = 0; i < resLabels.size; ++i) {
      const node = lBuf[i];
      const count = cBuf[i];
      const total = new Float64Array([tBuf[3 * i], tBuf[3 * i + 1], tBuf[3 * i + 2]]);
      const mean = new Float64Array([total[0] / count, total[1] / count, total[2] / count]);
      rag.add_node(node, {
        labels: [node],
        'pixel count': count,
        'total color': total,
        'mean color': mean,
      });
    }

    for (const [u, v, attrs] of rag.edges(true) as Array<[number, number, Record<string, any>]>) {
      const mu = rag._node.get(u)!['mean color'] as Float64Array;
      const mv = rag._node.get(v)!['mean color'] as Float64Array;
      const d0 = mu[0] - mv[0];
      const d1 = mu[1] - mv[1];
      const d2 = mu[2] - mv[2];
      const dist = Math.sqrt(d0 * d0 + d1 * d1 + d2 * d2);
      attrs.weight = mode === 'similarity' ? Math.exp(-(dist * dist) / sigma) : dist;
    }
    return rag;
  }

  function rag_boundary(
    labels: ArrayLikeInput,
    edge_map: ArrayLikeInput,
    connectivity = 2,
  ): RAG {
    const lblArr = asNDArray(labels);
    const edgeArr = asNDArray(edge_map);
    if (lblArr.ndim < 1 || lblArr.ndim > 3) {
      throw new Error('rag_boundary requires 1D..3D labels');
    }
    if (edgeArr.ndim !== lblArr.ndim || edgeArr.shape.some((d, i) => d !== lblArr.shape[i])) {
      throw new Error('edge_map shape must match labels shape');
    }
    const conn = Math.max(1, Math.min(connectivity | 0, lblArr.ndim));
    const res = withInputBuffer(mod, lblArr, (lPtr, lDt, lSh) =>
      withInputBuffer(mod, edgeArr, (ePtr, eDt, eSh) =>
        mod.graph_rag_boundary(lPtr, lDt, lSh, ePtr, eDt, eSh, conn),
      ),
    );
    const fArr = readOutputArray(mod, res.first);
    const sArr = readOutputArray(mod, res.second);
    const cArr = readOutputArray(mod, res.counts);
    const tArr = readOutputArray(mod, res.totals);

    const f = fArr.data as Float64Array;
    const s = sArr.data as Float64Array;
    const c = cArr.data as Float64Array;
    const t = tArr.data as Float64Array;

    const rag = new RAG();
    for (let i = 0; i < fArr.size; ++i) {
      const count = c[i];
      rag.add_edge(f[i], s[i], { weight: t[i] / count, count });
    }
    for (const [node, attrs] of rag._node.entries()) {
      attrs.labels = [node];
    }
    return rag;
  }

  function central_pixel(
    graph: CSRGraph | ArrayLikeInput,
    nodes: ArrayLikeInput | null = null,
    shape: readonly number[] | null = null,
    partition_size = 100,
  ): [number | number[], NDArray] {
    void partition_size;
    let indptr: Int32Array;
    let indices: Int32Array;
    let data: Float64Array;
    let n: number;

    if (graph && typeof graph === 'object' && 'indptr' in graph && 'indices' in graph && 'data' in graph) {
      const csr = graph as CSRGraph;
      n = csr.shape[0];
      indptr = csr.indptr instanceof Int32Array ? csr.indptr : Int32Array.from(csr.indptr);
      indices = csr.indices instanceof Int32Array ? csr.indices : Int32Array.from(csr.indices);
      data = csr.data instanceof Float64Array ? csr.data : Float64Array.from(csr.data);
    } else {
      const dense = asNDArray(graph);
      if (dense.ndim !== 2 || dense.shape[0] !== dense.shape[1]) {
        throw new Error('central_pixel expects a square CSR graph or 2D adjacency matrix');
      }
      n = dense.shape[0];
      const buf = dense.data as any;
      const ptrs = new Int32Array(n + 1);
      const cols: number[] = [];
      const vals: number[] = [];
      for (let r = 0; r < n; ++r) {
        ptrs[r] = cols.length;
        for (let c = 0; c < n; ++c) {
          const w = Number(buf[r * n + c]);
          if (w !== 0) {
            cols.push(c);
            vals.push(w);
          }
        }
      }
      ptrs[n] = cols.length;
      indptr = ptrs;
      indices = Int32Array.from(cols);
      data = Float64Array.from(vals);
    }

    const totals = withInputBuffer(mod, indptr, (rPtr, rDt, rSh) =>
      withInputBuffer(mod, indices, (cPtr, cDt, cSh) =>
        withInputBuffer(mod, data, (wPtr, wDt, wSh) =>
          readOutputArray(mod, mod.graph_rag_central_distances(n, rPtr, rDt, rSh, cPtr, cDt, cSh, wPtr, wDt, wSh)),
        ),
      ),
    );
    const tBuf = totals.data as Float64Array;
    let bestIdx = 0;
    let bestVal = tBuf[0];
    for (let i = 1; i < tBuf.length; ++i) {
      if (tBuf[i] < bestVal) {
        bestVal = tBuf[i];
        bestIdx = i;
      }
    }
    const nodeArr = nodes !== null && nodes !== undefined ? asNDArray(nodes) : null;
    const centerFlat = nodeArr ? Number((nodeArr.data as any)[bestIdx]) : bestIdx;
    const center = shape ? unravelIndex(centerFlat, shape) : centerFlat;
    return [center, totals];
  }

  function cut_threshold(
    labels: ArrayLikeInput,
    rag: RAG,
    thresh: number,
    in_place = true,
  ): NDArray {
    const lblArr = asNDArray(labels);
    const { min, max } = getArrayMinMax(lblArr);
    if (min < 0) throw new Error('Negative labels are not supported');
    const slots = Math.trunc(max) + 1;
    const working = in_place ? rag : rag.copy();

    const nodeList = Array.from(working._node.keys());
    const posMap = new Map<number, number>();
    nodeList.forEach((n, idx) => posMap.set(n, idx));

    const toRemove: [number, number][] = [];
    const kept: number[] = [];
    for (const [u, v, attrs] of working.edges(true) as Array<[number, number, Record<string, any>]>) {
      const w = attrs.weight;
      if (w === undefined) throw new Error('Missing edge weight');
      if (w >= thresh) {
        toRemove.push([u, v]);
      } else if (u !== v) {
        kept.push(posMap.get(u)!, posMap.get(v)!);
      }
    }
    working.remove_edges_from(toRemove);

    const edgesNd = new NDArray(Int32Array.from(kept), [kept.length / 2, 2], 'int32');
    const compArr = withInputBuffer(mod, edgesNd, (ptr, dt, sh) =>
      readOutputArray(mod, mod.graph_rag_components(nodeList.length, ptr, dt, sh)),
    );
    const comps = compArr.data as Int32Array;

    const mapping = new Int32Array(slots);
    for (let i = 0; i < slots; ++i) mapping[i] = i;
    for (let i = 0; i < nodeList.length; ++i) {
      const node = nodeList[i];
      const comp = comps[i];
      const nodeLabels: number[] = working._node.get(node)?.labels ?? [node];
      for (const lbl of nodeLabels) {
        mapping[lbl] = comp;
      }
    }

    const out = NDArray.zeros(lblArr.shape, lblArr.dtype as DTypeName);
    const src = lblArr.data as any;
    const dst = out.data as any;
    for (let i = 0; i < lblArr.size; ++i) {
      const m = mapping[Number(src[i])];
      dst[i] = out.dtype === 'int64' || out.dtype === 'uint64' ? BigInt(m) : m;
    }
    return out;
  }

  function cut_normalized(
    labels: ArrayLikeInput,
    rag: RAG,
    thresh = 0.001,
    num_cuts = 10,
    in_place = true,
    max_edge = 1.0,
    rng: any = null,
  ): NDArray {
    void rng;
    const lblArr = asNDArray(labels);
    const { min, max } = getArrayMinMax(lblArr);
    if (min < 0) throw new Error('Negative labels are not supported');
    const slots = Math.trunc(max) + 1;
    const working = in_place ? rag : rag.copy();
    for (const node of working._node.keys()) {
      working.add_edge(node, node, { weight: max_edge });
    }

    const relabelInPlace = (sub: RAG) => {
      const nodeList = Array.from(sub._node.keys());
      const n = nodeList.length;
      if (n > 2) {
        const posMap = new Map<number, number>();
        nodeList.forEach((node, idx) => posMap.set(node, idx));
        const colPtr = new Int32Array(n + 1);
        const rowIdxList: number[] = [];
        const weightList: number[] = [];
        let hasOffDiagonal = false;
        for (let j = 0; j < n; ++j) {
          colPtr[j] = rowIdxList.length;
          const u = nodeList[j];
          const colEntries: Array<[number, number]> = [];
          for (const [v, attrs] of sub._adj.get(u)!.entries()) {
            const i = posMap.get(v);
            if (i !== undefined) {
              const w = Number(attrs.weight ?? 1.0);
              colEntries.push([i, w]);
              if (i !== j && w !== 0) hasOffDiagonal = true;
            }
          }
          colEntries.sort((a, b) => a[0] - b[0]);
          for (const [r, w] of colEntries) {
            rowIdxList.push(r);
            weightList.push(w);
          }
        }
        colPtr[n] = rowIdxList.length;
        if (hasOffDiagonal) {
          const rowIdx = Int32Array.from(rowIdxList);
          const weights = Float64Array.from(weightList);
          const cutRes = withInputBuffer(mod, colPtr, (cPtr, cDt, cSh) =>
            withInputBuffer(mod, rowIdx, (rPtr, rDt, rSh) =>
              withInputBuffer(mod, weights, (wPtr, wDt, wSh) =>
                mod.graph_rag_spectral_cut(n, cPtr, cDt, cSh, rPtr, rDt, rSh, wPtr, wDt, wSh, num_cuts | 0),
              ),
            ),
          );
          const maskArr = readOutputArray(mod, cutRes.mask);
          if (cutRes.cost < thresh) {
            const mask = maskArr.data as Uint8Array;
            const left: number[] = [];
            const right: number[] = [];
            for (let i = 0; i < n; ++i) {
              if (mask[i]) left.push(nodeList[i]);
              else right.push(nodeList[i]);
            }
            if (left.length > 0 && right.length > 0) {
              const gLeft = sub.subgraph(left);
              const gRight = sub.subgraph(right);
              relabelInPlace(gLeft);
              relabelInPlace(gRight);
              for (const k of left) working._node.get(k)!['ncut label'] = gLeft._node.get(k)!['ncut label'];
              for (const k of right) working._node.get(k)!['ncut label'] = gRight._node.get(k)!['ncut label'];
              return;
            }
          }
        }
      }
      let minNode = nodeList[0];
      for (const node of nodeList) {
        if (node < minNode) minNode = node;
      }
      const lbl = sub._node.get(minNode)?.labels?.[0] ?? minNode;
      for (const k of nodeList) {
        sub._node.get(k)!['ncut label'] = lbl;
        working._node.get(k)!['ncut label'] = lbl;
      }
    };

    if (working.number_of_nodes() > 0) {
      relabelInPlace(working);
    }

    const mapping = new Int32Array(slots);
    for (const [node, attrs] of working._node.entries()) {
      const ncut = attrs['ncut label'] ?? node;
      const oldLabels: number[] = attrs.labels ?? [node];
      for (const ol of oldLabels) {
        mapping[ol] = ncut;
      }
    }
    const out = NDArray.zeros(lblArr.shape, lblArr.dtype as DTypeName);
    const src = lblArr.data as any;
    const dst = out.data as any;
    for (let i = 0; i < lblArr.size; ++i) {
      const m = mapping[Number(src[i])];
      dst[i] = out.dtype === 'int64' || out.dtype === 'uint64' ? BigInt(m) : m;
    }
    return out;
  }

  function merge_hierarchical(
    labels: ArrayLikeInput,
    rag: RAG,
    thresh: number,
    rag_copy: boolean,
    in_place_merge: boolean,
    merge_func: (rag: RAG, src: number, dst: number) => void,
    weight_func: (rag: RAG, src: number, dst: number, n: number) => Record<string, any>,
  ): NDArray {
    const lblArr = asNDArray(labels);
    const { min, max } = getArrayMinMax(lblArr);
    if (min < 0) throw new Error('Negative labels are not supported');
    const slots = Math.trunc(max) + 1;
    const working = rag_copy ? rag.copy() : rag;

    interface HeapItem {
      weight: number;
      src: number;
      dst: number;
      valid: boolean;
    }
    const heap = new MinHeap<HeapItem>((a, b) => a.weight - b.weight || a.src - b.src || a.dst - b.dst);
    for (const [u, v, attrs] of working.edges(true) as Array<[number, number, Record<string, any>]>) {
      const item: HeapItem = { weight: Number(attrs.weight), src: u, dst: v, valid: true };
      heap.push(item);
      attrs['heap item'] = item;
    }

    while (heap.size > 0 && heap.peek()!.weight < thresh) {
      const top = heap.pop()!;
      if (!top.valid) continue;
      let { src, dst } = top;
      for (const node of [src, dst]) {
        const nbrs = working._adj.get(node);
        if (nbrs) {
          for (const attrs of nbrs.values()) {
            if (attrs['heap item']) attrs['heap item'].valid = false;
          }
        }
      }
      if (!in_place_merge) {
        const newNode = working.next_id();
        working._add_node_silent(newNode);
        Object.assign(working._node.get(newNode)!, working._node.get(dst));
        for (const nbr of working.neighbors(dst)) {
          working.add_edge(nbr, newNode, { weight: working._adj.get(dst)!.get(nbr)!.weight });
        }
        working.remove_node(dst);
        dst = newNode;
      }
      merge_func(working, src, dst);
      const merged = working.merge_nodes(src, dst, weight_func);
      const nbrs = working._adj.get(merged);
      if (nbrs) {
        for (const [neighbor, attrs] of nbrs.entries()) {
          if (attrs['heap item']) attrs['heap item'].valid = false;
          const item: HeapItem = { weight: Number(attrs.weight), src: merged, dst: neighbor, valid: true };
          attrs['heap item'] = item;
          heap.push(item);
        }
      }
    }

    const mapping = new Int32Array(slots);
    for (let i = 0; i < slots; ++i) mapping[i] = i;
    let regionIdx = 0;
    for (const [node, attrs] of working._node.entries()) {
      const nodeLabels: number[] = attrs.labels ?? [node];
      for (const lbl of nodeLabels) {
        mapping[lbl] = regionIdx;
      }
      ++regionIdx;
    }

    const out = NDArray.zeros(lblArr.shape, lblArr.dtype as DTypeName);
    const srcData = lblArr.data as any;
    const dstData = out.data as any;
    for (let i = 0; i < lblArr.size; ++i) {
      const m = mapping[Number(srcData[i])];
      dstData[i] = out.dtype === 'int64' || out.dtype === 'uint64' ? BigInt(m) : m;
    }
    return out;
  }

  function maxflow_grid(
    source_caps: ArrayLikeInput,
    sink_caps: ArrayLikeInput,
    right_caps: ArrayLikeInput,
    down_caps: ArrayLikeInput,
    options: {
      diag1_caps?: ArrayLikeInput | null;
      diag2_caps?: ArrayLikeInput | null;
    } = {},
  ): [number, NDArray] {
    try {
      return withInputBuffer(mod, asNDArray(source_caps), (srcPtr, srcDt, srcSh) =>
        withInputBuffer(mod, asNDArray(sink_caps), (snkPtr, snkDt, snkSh) =>
          withInputBuffer(mod, asNDArray(right_caps), (rPtr, rDt, rSh) =>
            withInputBuffer(mod, asNDArray(down_caps), (dPtr, dDt, dSh) =>
              withOptionalInputBuffer(mod, options.diag1_caps ?? null, (d1Ptr, d1Dt, d1Sh, d1Arr) =>
                withOptionalInputBuffer(mod, options.diag2_caps ?? null, (d2Ptr, d2Dt, d2Sh, d2Arr) => {
                  const res = mod.graph_maxflow_grid(
                    srcPtr, srcDt, srcSh,
                    snkPtr, snkDt, snkSh,
                    rPtr, rDt, rSh,
                    dPtr, dDt, dSh,
                    d1Ptr, d1Dt, d1Sh, d1Arr !== null,
                    d2Ptr, d2Dt, d2Sh, d2Arr !== null,
                  );
                  const mask = readOutputArray(mod, res.mask);
                  return [Number(res.flow), mask];
                }),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function maxflow_graph(
    n_nodes: number,
    t_source: ArrayLikeInput,
    t_sink: ArrayLikeInput,
    edge_u: ArrayLikeInput,
    edge_v: ArrayLikeInput,
    edge_cap_uv: ArrayLikeInput,
    edge_cap_vu: ArrayLikeInput | null = null,
    options: { method?: 'bk' | 'push_relabel' } = {},
  ): [number, NDArray] {
    const method = options.method ?? 'bk';
    try {
      return withInputBuffer(mod, asNDArray(t_source), (tsPtr, tsDt, tsSh) =>
        withInputBuffer(mod, asNDArray(t_sink), (ttPtr, ttDt, ttSh) =>
          withInputBuffer(mod, asNDArray(edge_u), (euPtr, euDt, euSh) =>
            withInputBuffer(mod, asNDArray(edge_v), (evPtr, evDt, evSh) =>
              withInputBuffer(mod, asNDArray(edge_cap_uv), (uvPtr, uvDt, uvSh) =>
                withOptionalInputBuffer(mod, edge_cap_vu ?? null, (vuPtr, vuDt, vuSh, vuArr) => {
                  const res = mod.graph_maxflow_graph(
                    n_nodes,
                    tsPtr, tsDt, tsSh,
                    ttPtr, ttDt, ttSh,
                    euPtr, euDt, euSh,
                    evPtr, evDt, evSh,
                    uvPtr, uvDt, uvSh,
                    vuPtr, vuDt, vuSh, vuArr !== null,
                    method,
                  );
                  const mask = readOutputArray(mod, res.mask);
                  return [Number(res.flow), mask];
                }),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function normalizeEikonalSeedsAndValues(
    speedShape: readonly number[],
    seedsInput: ArrayLikeInput,
    seedValuesInput: number | ArrayLikeInput | null | undefined,
  ): { seedMask: NDArray; seedValuesArr: NDArray | null } {
    const rawSeeds = asNDArray(seedsInput);
    const sameShape =
      rawSeeds.ndim === speedShape.length &&
      rawSeeds.shape.every((dim, i) => dim === speedShape[i]);

    const ndim = speedShape.length;
    const total = speedShape.reduce((a, b) => a * b, 1);
    const seedMask = NDArray.zeros([...speedShape], 'uint8');
    const maskData = seedMask.data as Uint8Array;
    const seedFlatOrder: number[] = [];

    if (sameShape) {
      const sData = rawSeeds.data as any;
      for (let i = 0; i < total; ++i) {
        if (Number(sData[i]) !== 0) {
          maskData[i] = 1;
          seedFlatOrder.push(i);
        }
      }
    } else {
      let kCount = 0;
      if (rawSeeds.ndim === 1 && ndim === 1) {
        kCount = rawSeeds.shape[0];
      } else if (rawSeeds.ndim === 1 && rawSeeds.shape[0] === ndim) {
        kCount = 1;
      } else if (rawSeeds.ndim === 2 && rawSeeds.shape[1] === ndim) {
        kCount = rawSeeds.shape[0];
      } else {
        throw new Error('seeds must match speed.shape or have shape (K, speed.ndim)');
      }
      const strides = new Array<number>(ndim).fill(1);
      for (let d = ndim - 1; d-- > 0;) {
        strides[d] = strides[d + 1] * speedShape[d + 1];
      }
      const cData = rawSeeds.data as any;
      for (let k = 0; k < kCount; ++k) {
        let flat = 0;
        for (let d = 0; d < ndim; ++d) {
          let c = Math.trunc(Number(cData[k * ndim + d]));
          const ext = speedShape[d];
          if (c < 0) c += ext;
          if (c < 0 || c >= ext) {
            throw new RangeError('seed coordinate out of bounds');
          }
          flat += c * strides[d];
        }
        maskData[flat] = 1;
        seedFlatOrder.push(flat);
      }
    }

    if (seedValuesInput === null || seedValuesInput === undefined) {
      return { seedMask, seedValuesArr: null };
    }

    const svOut = NDArray.zeros([...speedShape], 'float64');
    const svData = svOut.data as Float64Array;
    if (typeof seedValuesInput === 'number') {
      for (const idx of seedFlatOrder) svData[idx] = seedValuesInput;
    } else {
      const rawSv = asNDArray(seedValuesInput);
      const svSameShape =
        rawSv.ndim === speedShape.length &&
        rawSv.shape.every((dim, i) => dim === speedShape[i]);
      const rawSvData = rawSv.data as any;
      if (rawSv.ndim === 0) {
        const v = Number(rawSvData[0]);
        for (const idx of seedFlatOrder) svData[idx] = v;
      } else if (svSameShape) {
        for (let i = 0; i < total; ++i) svData[i] = Number(rawSvData[i]);
      } else if (rawSv.ndim === 1 && rawSv.shape[0] === seedFlatOrder.length) {
        for (let k = 0; k < seedFlatOrder.length; ++k) svData[seedFlatOrder[k]] = Number(rawSvData[k]);
      } else {
        throw new Error('seed_values must be null, scalar, match speed.shape, or match seed count');
      }
    }
    return { seedMask, seedValuesArr: svOut };
  }

  function normalizeEikonalSpacing(ndim: number, spacing: number | ArrayLikeInput | null | undefined): number[] {
    if (spacing === null || spacing === undefined) {
      return new Array<number>(ndim).fill(1.0);
    }
    if (typeof spacing === 'number') {
      return new Array<number>(ndim).fill(spacing);
    }
    const arr = asNDArray(spacing);
    if (arr.ndim === 0) {
      return new Array<number>(ndim).fill(Number((arr.data as any)[0]));
    }
    if (arr.ndim === 1 && arr.shape[0] === ndim) {
      return Array.from({ length: ndim }, (_, d) => Number((arr.data as any)[d]));
    }
    throw new Error('spacing must be null, scalar, or length speed.ndim');
  }

  function fast_marching(
    speed: ArrayLikeInput,
    seeds: ArrayLikeInput,
    options: {
      seed_values?: number | ArrayLikeInput | null;
      spacing?: number | ArrayLikeInput | null;
    } = {},
  ): NDArray {
    const spdArr = asNDArray(speed);
    const { seedMask, seedValuesArr } = normalizeEikonalSeedsAndValues(
      spdArr.shape, seeds, options.seed_values,
    );
    const spacingArr = normalizeEikonalSpacing(spdArr.ndim, options.spacing);
    const vecSpacing = toVecDouble(mod, spacingArr);
    try {
      return withInputBuffer(mod, spdArr, (spdPtr, spdDt, spdSh) =>
        withInputBuffer(mod, seedMask, (seedPtr, seedDt, seedSh) =>
          withOptionalInputBuffer(mod, seedValuesArr, (svPtr, svDt, svSh, svArr) =>
            readOutputArray(
              mod,
              mod.graph_fast_marching(
                spdPtr, spdDt, spdSh,
                seedPtr, seedDt, seedSh,
                svPtr, svDt, svSh, svArr !== null,
                vecSpacing,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vecSpacing.delete();
    }
  }

  function fast_sweeping(
    speed: ArrayLikeInput,
    seeds: ArrayLikeInput,
    options: {
      seed_values?: number | ArrayLikeInput | null;
      spacing?: number | ArrayLikeInput | null;
      tol?: number;
      max_iters?: number;
    } = {},
  ): NDArray {
    const spdArr = asNDArray(speed);
    const { seedMask, seedValuesArr } = normalizeEikonalSeedsAndValues(
      spdArr.shape, seeds, options.seed_values,
    );
    const spacingArr = normalizeEikonalSpacing(spdArr.ndim, options.spacing);
    const vecSpacing = toVecDouble(mod, spacingArr);
    const tol = options.tol ?? 1e-9;
    const max_iters = options.max_iters ?? 50;
    try {
      return withInputBuffer(mod, spdArr, (spdPtr, spdDt, spdSh) =>
        withInputBuffer(mod, seedMask, (seedPtr, seedDt, seedSh) =>
          withOptionalInputBuffer(mod, seedValuesArr, (svPtr, svDt, svSh, svArr) =>
            readOutputArray(
              mod,
              mod.graph_fast_sweeping(
                spdPtr, spdDt, spdSh,
                seedPtr, seedDt, seedSh,
                svPtr, svDt, svSh, svArr !== null,
                vecSpacing, tol, max_iters,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vecSpacing.delete();
    }
  }

  return {
    MCP,
    MCP_Connect,
    MCP_Flexible,
    MCP_Geometric,
    RAG,
    central_pixel,
    cut_normalized,
    cut_threshold,
    fast_marching,
    fast_sweeping,
    maxflow_graph,
    maxflow_grid,
    merge_hierarchical,
    pixel_graph,
    rag_boundary,
    rag_mean_color,
    route_through_array,
    shortest_path,
  };
}
