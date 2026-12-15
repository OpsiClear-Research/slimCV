import { isOptionsObject } from '../helpers.js';
import {
  NDArray,
  NDArrayInput,
  asNDArray,
  readOutputArray,
  readOutputArrayList,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
  withWasmInput,
} from '../ndarray.js';
import { SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArrayInput;
export type SpatialMetric = 'l2' | 'l2_sq' | 'l1' | 'cosine' | 'hamming';
export type PolygonBooleanOp = 'intersection' | 'union' | 'difference' | 'xor' | string;
export type OffsetJoinType = 'miter' | 'bevel' | 'round' | string;
export interface OffsetPolygonOptions {
  join_type?: OffsetJoinType;
  miter_limit?: number;
  arc_segments?: number;
}
export type MinAreaRectResult = [number, number, number, number, number, NDArray];
export type MinEnclosingCircleResult = [number, number, number];

interface HandleState {
  handle: any;
  disposed: boolean;
}

const handleStates = new WeakMap<object, HandleState>();

function getAliveHandle(obj: object, name: string): any {
  const st = handleStates.get(obj);
  if (!st || st.disposed || !st.handle) {
    throw new Error(`${name} has been disposed`);
  }
  return st.handle;
}

function disposeHandle(obj: object): void {
  const st = handleStates.get(obj);
  if (st && !st.disposed && st.handle) {
    st.handle.delete();
    st.handle = null;
    st.disposed = true;
  }
}

export function createSpatialModule(mod: SlimCVWasmModule) {
  class KDTree {
    constructor(data: ArrayInput, metric: SpatialMetric = 'l2', leaf_size = 16) {
      try {
        const handle = withWasmInput(
          mod,
          data,
          (ptr, dt, sh) => new mod.SpatialKDTree(ptr, dt, sh, metric, leaf_size),
        );
        handleStates.set(this, { handle, disposed: false });
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    query_knn(queries: ArrayInput, k = 1): [NDArray, NDArray] {
      const handle = getAliveHandle(this, 'KDTree');
      try {
        const res = withWasmInput(mod, queries, (ptr, dt, sh) =>
          readOutputArrayList(mod, handle.queryKnn(ptr, dt, sh, k)),
        );
        return [res[0], res[1]];
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    query_radius(queries: ArrayInput, radius: number): [NDArray, NDArray, NDArray] {
      const handle = getAliveHandle(this, 'KDTree');
      try {
        const res = withWasmInput(mod, queries, (ptr, dt, sh) =>
          readOutputArrayList(mod, handle.queryRadius(ptr, dt, sh, radius)),
        );
        return [res[0], res[1], res[2]];
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get size(): number {
      return getAliveHandle(this, 'KDTree').size();
    }

    get dim(): number {
      return getAliveHandle(this, 'KDTree').dim();
    }

    get metric(): string {
      return getAliveHandle(this, 'KDTree').metric();
    }

    dispose(): void {
      disposeHandle(this);
    }
  }

  class MultiIndexHash {
    constructor(data: ArrayInput, num_substrings = 0) {
      try {
        const handle = withWasmInput(
          mod,
          data,
          (ptr, dt, sh) => new mod.SpatialMultiIndexHash(ptr, dt, sh, num_substrings),
        );
        handleStates.set(this, { handle, disposed: false });
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    query_knn(queries: ArrayInput, k = 1): [NDArray, NDArray] {
      const handle = getAliveHandle(this, 'MultiIndexHash');
      try {
        const res = withWasmInput(mod, queries, (ptr, dt, sh) =>
          readOutputArrayList(mod, handle.queryKnn(ptr, dt, sh, k)),
        );
        return [res[0], res[1]];
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    query_radius(queries: ArrayInput, radius: number): [NDArray, NDArray, NDArray] {
      const handle = getAliveHandle(this, 'MultiIndexHash');
      try {
        const res = withWasmInput(mod, queries, (ptr, dt, sh) =>
          readOutputArrayList(mod, handle.queryRadius(ptr, dt, sh, radius)),
        );
        return [res[0], res[1], res[2]];
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get size(): number {
      return getAliveHandle(this, 'MultiIndexHash').size();
    }

    get bytes_per_desc(): number {
      return getAliveHandle(this, 'MultiIndexHash').bytesPerDesc();
    }

    get num_substrings(): number {
      return getAliveHandle(this, 'MultiIndexHash').numSubstrings();
    }

    dispose(): void {
      disposeHandle(this);
    }
  }

  class HNSWIndex {
    constructor(
      dim: number,
      metric: SpatialMetric = 'l2',
      M = 16,
      ef_construction = 200,
      ef_search = 64,
      seed = 42,
    ) {
      try {
        const handle = new mod.SpatialHNSWIndex(dim, metric, M, ef_construction, ef_search, seed);
        handleStates.set(this, { handle, disposed: false });
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    add(data: ArrayInput): void {
      const handle = getAliveHandle(this, 'HNSWIndex');
      try {
        withWasmInput(mod, data, (ptr, dt, sh) => {
          handle.add(ptr, dt, sh);
        });
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    set_ef_search(ef_search: number): void {
      const handle = getAliveHandle(this, 'HNSWIndex');
      try {
        handle.setEfSearch(ef_search);
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get ef_search(): number {
      return getAliveHandle(this, 'HNSWIndex').efSearch();
    }

    set ef_search(value: number) {
      this.set_ef_search(value);
    }

    query_knn(queries: ArrayInput, k = 1): [NDArray, NDArray] {
      const handle = getAliveHandle(this, 'HNSWIndex');
      try {
        const res = withWasmInput(mod, queries, (ptr, dt, sh) =>
          readOutputArrayList(mod, handle.queryKnn(ptr, dt, sh, k)),
        );
        return [res[0], res[1]];
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get size(): number {
      return getAliveHandle(this, 'HNSWIndex').size();
    }

    get dim(): number {
      return getAliveHandle(this, 'HNSWIndex').dim();
    }

    get metric(): string {
      return getAliveHandle(this, 'HNSWIndex').metric();
    }

    dispose(): void {
      disposeHandle(this);
    }
  }

  function knn_match(
    queries: ArrayInput,
    database: ArrayInput,
    k = 1,
    metric: SpatialMetric = 'l2',
  ): [NDArray, NDArray] {
    try {
      const res = withWasmInput(mod, queries, (qPtr, qDt, qSh) =>
        withWasmInput(mod, database, (dbPtr, dbDt, dbSh) =>
          readOutputArrayList(mod, mod.spatial_knn_match(qPtr, qDt, qSh, dbPtr, dbDt, dbSh, k, metric)),
        ),
      );
      return [res[0], res[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function radius_match(
    queries: ArrayInput,
    database: ArrayInput,
    radius: number,
    metric: SpatialMetric = 'l2',
  ): [NDArray, NDArray, NDArray] {
    try {
      const res = withWasmInput(mod, queries, (qPtr, qDt, qSh) =>
        withWasmInput(mod, database, (dbPtr, dbDt, dbSh) =>
          readOutputArrayList(mod, mod.spatial_radius_match(qPtr, qDt, qSh, dbPtr, dbDt, dbSh, radius, metric)),
        ),
      );
      return [res[0], res[1], res[2]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function ratio_filter_matches(
    indices: ArrayInput,
    distances: ArrayInput,
    ratio = 0.75,
  ): [NDArray, NDArray, NDArray] {
    try {
      const res = withWasmInput(mod, indices, (iPtr, iDt, iSh) =>
        withWasmInput(mod, distances, (dPtr, dDt, dSh) =>
          readOutputArrayList(mod, mod.spatial_ratio_filter(iPtr, iDt, iSh, dPtr, dDt, dSh, ratio)),
        ),
      );
      return [res[0], res[1], res[2]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function linear_sum_assignment(
    cost_matrix: ArrayInput,
    maximizeOrOpts: boolean | { maximize?: boolean } = false,
  ): [NDArray, NDArray] {
    const maximize = isOptionsObject(maximizeOrOpts)
      ? Boolean(maximizeOrOpts.maximize ?? false)
      : Boolean(maximizeOrOpts);
    try {
      const res = withWasmInput(mod, cost_matrix, (ptr, dt, sh) =>
        readOutputArrayList(mod, mod.spatial_linear_sum_assignment(ptr, dt, sh, maximize)),
      );
      return [res[0], res[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  class Delaunay {
    constructor(points: ArrayInput) {
      try {
        const handle = withWasmInput(
          mod,
          points,
          (ptr, dt, sh) => new mod.SpatialDelaunay(ptr, dt, sh),
        );
        handleStates.set(this, { handle, disposed: false });
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get simplices(): NDArray {
      const handle = getAliveHandle(this, 'Delaunay');
      try {
        return readOutputArray(mod, handle.simplices());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get neighbors(): NDArray {
      const handle = getAliveHandle(this, 'Delaunay');
      try {
        return readOutputArray(mod, handle.neighbors());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get points(): NDArray {
      const handle = getAliveHandle(this, 'Delaunay');
      try {
        return readOutputArray(mod, handle.points());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get num_simplices(): number {
      return getAliveHandle(this, 'Delaunay').numSimplices();
    }

    get num_points(): number {
      return getAliveHandle(this, 'Delaunay').numPoints();
    }

    find_simplex(query_points: ArrayInput): NDArray | number {
      const handle = getAliveHandle(this, 'Delaunay');
      const arr = asNDArray(query_points);
      try {
        if (arr.ndim === 1 && arr.shape[0] === 2) {
          const out = withWasmInput(mod, arr.reshape(1, 2), (ptr, dt, sh) =>
            readOutputArray(mod, handle.findSimplex(ptr, dt, sh)),
          );
          return Number(out.data[0]);
        }
        return withWasmInput(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, handle.findSimplex(ptr, dt, sh)),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    dispose(): void {
      disposeHandle(this);
    }

    delete(): void {
      disposeHandle(this);
    }
  }

  class Voronoi {
    constructor(points: ArrayInput) {
      try {
        const handle = withWasmInput(
          mod,
          points,
          (ptr, dt, sh) => new mod.SpatialVoronoi(ptr, dt, sh),
        );
        handleStates.set(this, { handle, disposed: false });
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get vertices(): NDArray {
      const handle = getAliveHandle(this, 'Voronoi');
      try {
        return readOutputArray(mod, handle.vertices());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get points(): NDArray {
      const handle = getAliveHandle(this, 'Voronoi');
      try {
        return readOutputArray(mod, handle.points());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get ridge_points(): NDArray {
      const handle = getAliveHandle(this, 'Voronoi');
      try {
        return readOutputArray(mod, handle.ridgePoints());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get ridge_vertices(): NDArray {
      const handle = getAliveHandle(this, 'Voronoi');
      try {
        return readOutputArray(mod, handle.ridgeVertices());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get regions(): number[][] {
      const handle = getAliveHandle(this, 'Voronoi');
      try {
        const [offsets, indices] = readOutputArrayList(mod, handle.regionsCsr());
        const off = offsets.data as Int32Array;
        const idx = indices.data as Int32Array;
        const n = Math.max(0, off.length - 1);
        const out: number[][] = new Array(n);
        for (let i = 0; i < n; ++i) {
          const start = off[i];
          const end = off[i + 1];
          const reg = new Array<number>(end - start);
          for (let j = start; j < end; ++j) {
            reg[j - start] = idx[j];
          }
          out[i] = reg;
        }
        return out;
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get num_vertices(): number {
      return getAliveHandle(this, 'Voronoi').numVertices();
    }

    get num_ridges(): number {
      return getAliveHandle(this, 'Voronoi').numRidges();
    }

    get num_points(): number {
      return getAliveHandle(this, 'Voronoi').numPoints();
    }

    dispose(): void {
      disposeHandle(this);
    }

    delete(): void {
      disposeHandle(this);
    }
  }

  class ConvexHull {
    constructor(points: ArrayInput) {
      try {
        const handle = withWasmInput(
          mod,
          points,
          (ptr, dt, sh) => new mod.SpatialConvexHull(ptr, dt, sh),
        );
        handleStates.set(this, { handle, disposed: false });
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get vertices(): NDArray {
      const handle = getAliveHandle(this, 'ConvexHull');
      try {
        return readOutputArray(mod, handle.vertices());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get simplices(): NDArray {
      const handle = getAliveHandle(this, 'ConvexHull');
      try {
        return readOutputArray(mod, handle.simplices());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get points(): NDArray {
      const handle = getAliveHandle(this, 'ConvexHull');
      try {
        return readOutputArray(mod, handle.points());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get volume(): number {
      return getAliveHandle(this, 'ConvexHull').volume();
    }

    get area(): number {
      return getAliveHandle(this, 'ConvexHull').area();
    }

    get dim(): number {
      return getAliveHandle(this, 'ConvexHull').dim();
    }

    dispose(): void {
      disposeHandle(this);
    }

    delete(): void {
      disposeHandle(this);
    }
  }

  function min_area_rect(points: ArrayInput): MinAreaRectResult {
    try {
      const res = withWasmInput(mod, points, (ptr, dt, sh) =>
        mod.spatial_min_area_rect(ptr, dt, sh),
      );
      const corners = readOutputArray(mod, res.corners);
      return [
        res.center_x,
        res.center_y,
        res.width,
        res.height,
        res.angle_rad,
        corners,
      ];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function min_enclosing_circle(points: ArrayInput): MinEnclosingCircleResult {
    try {
      const res = withWasmInput(mod, points, (ptr, dt, sh) =>
        mod.spatial_min_enclosing_circle(ptr, dt, sh),
      );
      return [res.center_x, res.center_y, res.radius];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function clip_polygon_convex(subject: ArrayInput, clip_polygon: ArrayInput): NDArray {
    try {
      return withWasmInput(mod, subject, (sPtr, sDt, sSh) =>
        withWasmInput(mod, clip_polygon, (cPtr, cDt, cSh) =>
          readOutputArray(mod, mod.spatial_clip_polygon_convex(sPtr, sDt, sSh, cPtr, cDt, cSh)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function extractPolygonRings(res: any): NDArray[] {
    let ptsArr: NDArray;
    try {
      ptsArr = readOutputArray(mod, res.points);
    } catch (err) {
      try { res.offsets?.delete?.(); } catch {}
      throw err;
    }
    const offArr = readOutputArray(mod, res.offsets);
    const ptsData = ptsArr.data as Float64Array;
    const offData = offArr.data as Int32Array;
    const k = Math.max(0, offData.length - 1);
    const rings: NDArray[] = new Array(k);
    for (let i = 0; i < k; ++i) {
      const start = offData[i];
      const end = offData[i + 1];
      const nPts = end - start;
      rings[i] = new NDArray(ptsData.slice(start * 2, end * 2), [nPts, 2], 'float64');
    }
    return rings;
  }

  function polygon_boolean(
    poly_a: ArrayInput,
    poly_b: ArrayInput,
    opOrOpts: PolygonBooleanOp | { op?: PolygonBooleanOp } = 'intersection',
  ): NDArray[] {
    const op = isOptionsObject(opOrOpts) ? (opOrOpts.op ?? 'intersection') : opOrOpts;
    try {
      const res = withWasmInput(mod, poly_a, (aPtr, aDt, aSh) =>
        withWasmInput(mod, poly_b, (bPtr, bDt, bSh) =>
          mod.spatial_polygon_boolean(aPtr, aDt, aSh, bPtr, bDt, bSh, op),
        ),
      );
      return extractPolygonRings(res);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  /** Compute a 2D Constrained Delaunay Triangulation returning `(T, 3)` int32 triangle indices. */
  function constrained_delaunay(
    points: ArrayInput,
    edges: ArrayInput | null = null,
  ): NDArray {
    try {
      return withInputBuffer(mod, points, (pPtr, pDt, pSh) =>
        withOptionalInputBuffer(mod, edges, (ePtr, eDt, eSh, eArr) =>
          readOutputArray(
            mod,
            mod.spatial_constrained_delaunay(
              pPtr,
              pDt,
              pSh,
              eArr !== null,
              ePtr,
              eDt,
              eSh,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  /** Offset a 2D simple polygon by signed `distance` (`>0` outward, `<0` inward), returning boundary rings. */
  function offset_polygon(
    polygon: ArrayInput,
    distance: number,
    joinTypeOrOpts: OffsetJoinType | OffsetPolygonOptions = 'miter',
    miter_limit = 2.0,
    arc_segments = 8,
  ): NDArray[] {
    let join_type: OffsetJoinType = 'miter';
    if (isOptionsObject(joinTypeOrOpts)) {
      join_type = joinTypeOrOpts.join_type ?? 'miter';
      miter_limit = joinTypeOrOpts.miter_limit ?? 2.0;
      arc_segments = joinTypeOrOpts.arc_segments ?? 8;
    } else {
      join_type = joinTypeOrOpts;
    }
    try {
      const res = withInputBuffer(mod, polygon, (ptr, dt, sh) =>
        mod.spatial_offset_polygon(
          ptr,
          dt,
          sh,
          Number(distance),
          join_type,
          Number(miter_limit),
          arc_segments | 0,
        ),
      );
      return extractPolygonRings(res);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    ConvexHull,
    Delaunay,
    HNSWIndex,
    KDTree,
    MultiIndexHash,
    Voronoi,
    clip_polygon_convex,
    constrained_delaunay,
    knn_match,
    linear_sum_assignment,
    min_area_rect,
    min_enclosing_circle,
    offset_polygon,
    polygon_boolean,
    radius_match,
    ratio_filter_matches,
  };
}
