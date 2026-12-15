import { getNodeBuiltin, isOptionsObject } from '../helpers.js';
import {
  HeapNDArray,
  NDArray,
  NDArrayInput,
  allocTypedArray,
  asNDArray,
  readOutputArray,
  readOutputArrayList,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
} from '../ndarray.js';
import { SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArrayInput;
export type IcpRobustLoss = 'linear' | 'huber' | 'tukey' | 'cauchy' | 'soft_l1';

export class IcpResult {
  transformation: NDArray;
  fitness: number;
  inlier_rmse: number;
  iterations: number;
  correspondence_count?: number;
  converged: boolean;

  constructor(fields: {
    transformation: NDArray;
    fitness: number;
    inlier_rmse: number;
    iterations: number;
    correspondence_count?: number;
    converged: boolean;
  }) {
    this.transformation = fields.transformation;
    this.fitness = fields.fitness;
    this.inlier_rmse = fields.inlier_rmse;
    this.iterations = fields.iterations;
    if (fields.correspondence_count !== undefined) {
      this.correspondence_count = fields.correspondence_count;
    }
    this.converged = fields.converged;
  }
}

export interface VoxelDownsampleOptions {
  normals?: ArrayInput | null;
  colors?: ArrayInput | null;
}

export interface EstimateNormalsOptions {
  radius?: number | null;
  max_nn?: number;
  orient_consistent?: boolean;
  k_mst?: number;
}

export interface IcpPointToPointOptions {
  init_transform?: ArrayInput | null;
  max_correspondence_distance?: number;
  max_iters?: number;
  tolerance?: number;
  robust_loss?: IcpRobustLoss;
  robust_scale?: number;
}

export interface IcpPointToPlaneOptions {
  init_transform?: ArrayInput | null;
  max_correspondence_distance?: number;
  max_iters?: number;
  tolerance?: number;
  robust_loss?: IcpRobustLoss;
  robust_scale?: number;
}

export interface TsdfVolumeOptions {
  voxel_size?: number;
  sdf_trunc?: number;
  block_size?: number;
}

export interface TsdfIntegrateOptions {
  rgb?: ArrayInput | null;
  depth_scale?: number;
  depth_trunc?: number;
}

export interface MeshDecimateQemOptions {
  boundary_weight?: number;
}

export interface MeshSmoothTaubinOptions {
  iterations?: number;
  lam?: number;
  mu?: number;
}

export interface PlyMeshData {
  verts: NDArray;
  faces: NDArray;
  normals: NDArray | null;
  colors: NDArray | null;
}

export interface WritePlyOptions {
  faces?: ArrayInput | null;
  normals?: ArrayInput | null;
  colors?: ArrayInput | null;
  binary?: boolean;
}

export interface ObjMeshData {
  verts: NDArray;
  faces: NDArray;
  normals: NDArray | null;
}

export interface WriteObjOptions {
  normals?: ArrayInput | null;
}

export interface PoissonSurfaceReconstructionOptions {
  depth?: number;
  point_weight?: number;
  scale?: number;
}

export interface PatchMatchMvsOptions {
  ref_index?: number;
  window_radius?: number;
  iterations?: number;
  geometric_consistency?: boolean;
}

export interface ComputeFpfhOptions {
  radius?: number;
  max_nn?: number;
}

export interface RegisterGlobalRansacOptions {
  distance_threshold?: number;
  ransac_n?: number;
  max_iterations?: number;
  mutual_filter?: boolean;
  seed?: number;
}

export interface ColoredIcpOptions {
  max_correspondence_distance?: number;
  init?: ArrayInput | null;
  lambda_geometric?: number;
  max_iterations?: number;
  relative_fitness?: number;
  relative_rmse?: number;
  source_normals?: ArrayInput | null;
  target_normals?: ArrayInput | null;
}

export interface RegisterNdtOptions {
  resolution?: number;
  init?: ArrayInput | null;
  max_iterations?: number;
  step_size?: number;
  outlier_ratio?: number;
  relative_eps?: number;
}

export interface MeshGeodesicDistanceOptions {
  time_scale?: number;
}

export interface MeshRemeshIsotropicOptions {
  iterations?: number;
  project_to_surface?: boolean;
}

export interface MeshFillHolesOptions {
  max_boundary_edges?: number;
}

export interface RasterizeGaussians3dOptions {
  bg_color?: ArrayInput;
  near_plane?: number;
  eps2d?: number;
}

export interface RasterizeGaussians3dBackwardOptions extends RasterizeGaussians3dOptions {
  d_depth?: ArrayInput | null;
  d_alpha?: ArrayInput | null;
}

interface WasmMeshBVHHandle {
  intersectRays(
    oPtr: number, oDt: number, oSh: any,
    dPtr: number, dDt: number, dSh: any,
  ): any;
  closestPoints(qPtr: number, qDt: number, qSh: any): any;
  signedDistance(qPtr: number, qDt: number, qSh: any): any;
  delete(): void;
}

interface WasmRegResultHandle {
  transformation: any;
  fitness: number;
  inlier_rmse: number;
  iterations: number;
  correspondence_count?: number;
  converged: boolean;
  delete(): void;
}

type WasmExt = SlimCVWasmModule & {
  WasmMeshBVH: {
    new (
      vPtr: number, vDt: number, vSh: any,
      fPtr: number, fDt: number, fSh: any,
    ): WasmMeshBVHHandle;
  };
  vision3d_compute_fpfh(
    ptsPtr: number, ptsDt: number, ptsSh: any,
    nrmPtr: number, nrmDt: number, nrmSh: any,
    radius: number,
    maxNn: number,
  ): any;
  vision3d_register_global_ransac(
    srcPtr: number, srcDt: number, srcSh: any,
    tgtPtr: number, tgtDt: number, tgtSh: any,
    sfPtr: number, sfDt: number, sfSh: any,
    tfPtr: number, tfDt: number, tfSh: any,
    distanceThreshold: number,
    ransacN: number,
    maxIterations: number,
    mutualFilter: boolean,
    seed: number,
  ): WasmRegResultHandle;
  vision3d_colored_icp(
    srcPtr: number, srcDt: number, srcSh: any,
    tgtPtr: number, tgtDt: number, tgtSh: any,
    scPtr: number, scDt: number, scSh: any,
    tcPtr: number, tcDt: number, tcSh: any,
    maxCorrespondenceDistance: number,
    initPtr: number, initDt: number, initSh: any, hasInit: boolean,
    lambdaGeometric: number,
    maxIterations: number,
    relativeFitness: number,
    relativeRmse: number,
    snPtr: number, snDt: number, snSh: any, hasSourceNormals: boolean,
    tnPtr: number, tnDt: number, tnSh: any, hasTargetNormals: boolean,
  ): WasmRegResultHandle;
  vision3d_register_ndt(
    srcPtr: number, srcDt: number, srcSh: any,
    tgtPtr: number, tgtDt: number, tgtSh: any,
    resolution: number,
    initPtr: number, initDt: number, initSh: any, hasInit: boolean,
    maxIterations: number,
    stepSize: number,
    outlierRatio: number,
    relativeEps: number,
  ): WasmRegResultHandle;
  vision3d_mesh_geodesic_distance(
    vPtr: number, vDt: number, vSh: any,
    fPtr: number, fDt: number, fSh: any,
    sPtr: number, sDt: number, sSh: any,
    timeScale: number,
  ): any;
  vision3d_mesh_remesh_isotropic(
    vPtr: number, vDt: number, vSh: any,
    fPtr: number, fDt: number, fSh: any,
    targetEdgeLength: number,
    iterations: number,
    projectToSurface: boolean,
  ): any;
  vision3d_mesh_fill_holes(
    vPtr: number, vDt: number, vSh: any,
    fPtr: number, fDt: number, fSh: any,
    maxBoundaryEdges: number,
  ): any;
  vision3d_mesh_parameterize_lscm(
    vPtr: number, vDt: number, vSh: any,
    fPtr: number, fDt: number, fSh: any,
  ): any;
  vision3d_rasterize_gaussians_3d(
    meansPtr: number, meansDt: number, meansSh: any,
    scalesPtr: number, scalesDt: number, scalesSh: any,
    quatsPtr: number, quatsDt: number, quatsSh: any,
    opacitiesPtr: number, opacitiesDt: number, opacitiesSh: any,
    colorsPtr: number, colorsDt: number, colorsSh: any,
    viewmatPtr: number, viewmatDt: number, viewmatSh: any,
    kPtr: number, kDt: number, kSh: any,
    height: number,
    width: number,
    bgR: number,
    bgG: number,
    bgB: number,
    nearPlane: number,
    eps2d: number,
  ): any;
  vision3d_rasterize_gaussians_3d_backward(
    meansPtr: number, meansDt: number, meansSh: any,
    scalesPtr: number, scalesDt: number, scalesSh: any,
    quatsPtr: number, quatsDt: number, quatsSh: any,
    opacitiesPtr: number, opacitiesDt: number, opacitiesSh: any,
    colorsPtr: number, colorsDt: number, colorsSh: any,
    viewmatPtr: number, viewmatDt: number, viewmatSh: any,
    kPtr: number, kDt: number, kSh: any,
    height: number,
    width: number,
    dImgPtr: number, dImgDt: number, dImgSh: any, hasDImage: boolean,
    dDepthPtr: number, dDepthDt: number, dDepthSh: any, hasDDepth: boolean,
    dAlphaPtr: number, dAlphaDt: number, dAlphaSh: any, hasDAlpha: boolean,
    bgR: number,
    bgG: number,
    bgB: number,
    nearPlane: number,
    eps2d: number,
  ): any;
};

function isPlainOptionsObject(v: unknown): v is Record<string, any> {
  return isOptionsObject(v) && !(v instanceof HeapNDArray);
}

function parseBgColor(bg_color: ArrayInput | undefined): [number, number, number] {
  if (bg_color === undefined) return [0, 0, 0];
  const arr = asNDArray(bg_color).astype('float64');
  if (arr.size !== 3 || arr.ndim > 2) {
    throw new Error('bg_color must have 3 elements');
  }
  const d = arr.data as Float64Array;
  return [Number(d[0]), Number(d[1]), Number(d[2])];
}

function stackImageSequence(images: ArrayInput | ArrayInput[]): ArrayInput {
  if (!Array.isArray(images)) {
    return images;
  }
  if (images.length === 0 || typeof images[0] === 'number') {
    return images;
  }
  const nds = images.map((img) => asNDArray(img));
  const m = nds.length;
  const firstShape = nds[0].shape;
  if (firstShape.length !== 2 && firstShape.length !== 3) {
    throw new Error('Each image in sequence must have shape (H, W) or (H, W, C)');
  }
  const firstDType = nds[0].dtype;
  let sameDType = true;
  for (let i = 1; i < m; ++i) {
    const sh = nds[i].shape;
    if (sh.length !== firstShape.length || sh.some((d, idx) => d !== firstShape[idx])) {
      throw new Error('All images in sequence must have identical shapes');
    }
    if (nds[i].dtype !== firstDType) {
      sameDType = false;
    }
  }
  const perImgElems = nds[0].size;
  const outDType = sameDType ? firstDType : 'float64';
  const outData = allocTypedArray(outDType, m * perImgElems);
  for (let i = 0; i < m; ++i) {
    let src = nds[i];
    if (!sameDType) {
      const origDt = src.dtype;
      src = src.astype('float64');
      if (origDt === 'uint8') {
        const d = src.data as Float64Array;
        for (let j = 0; j < d.length; ++j) d[j] /= 255.0;
      } else if (origDt === 'uint16') {
        const d = src.data as Float64Array;
        for (let j = 0; j < d.length; ++j) d[j] /= 65535.0;
      }
    }
    (outData as any).set(src.data as any, i * perImgElems);
  }
  return new NDArray(outData, [m, ...firstShape], outDType);
}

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

function readIcpResult(mod: SlimCVWasmModule, rawRes: WasmRegResultHandle): IcpResult {
  try {
    const transformation = readOutputArray(mod, rawRes.transformation);
    return new IcpResult({
      transformation,
      fitness: rawRes.fitness,
      inlier_rmse: rawRes.inlier_rmse,
      iterations: rawRes.iterations,
      correspondence_count: rawRes.correspondence_count,
      converged: rawRes.converged,
    });
  } finally {
    rawRes.delete();
  }
}

export function createVision3DModule(mod: SlimCVWasmModule) {
  const wasm = mod as WasmExt;
  const virtualFiles = new Map<string, Uint8Array>();

  class TSDFVolume {
    constructor(
      voxelSizeOrOpts: number | TsdfVolumeOptions = 0.02,
      sdf_trunc = 0.06,
      block_size = 8,
    ) {
      let voxel_size = 0.02;
      if (isOptionsObject(voxelSizeOrOpts)) {
        voxel_size = voxelSizeOrOpts.voxel_size ?? 0.02;
        sdf_trunc = voxelSizeOrOpts.sdf_trunc ?? 0.06;
        block_size = voxelSizeOrOpts.block_size ?? 8;
      } else {
        voxel_size = voxelSizeOrOpts;
      }
      try {
        const handle = new mod.WasmTSDFVolume(voxel_size, sdf_trunc, block_size | 0);
        handleStates.set(this, { handle, disposed: false });
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    integrate(
      depth: ArrayInput,
      K: ArrayInput,
      pose: ArrayInput,
      rgbOrOpts: ArrayInput | TsdfIntegrateOptions | null = {},
      depth_scale = 1.0,
      depth_trunc = 5.0,
    ): void {
      const handle = getAliveHandle(this, 'TSDFVolume');
      let rgb: ArrayInput | null | undefined = null;
      if (isOptionsObject(rgbOrOpts)) {
        const opts = rgbOrOpts as TsdfIntegrateOptions;
        rgb = opts.rgb ?? null;
        depth_scale = opts.depth_scale ?? 1.0;
        depth_trunc = opts.depth_trunc ?? 5.0;
      } else {
        rgb = rgbOrOpts;
      }
      try {
        withInputBuffer(mod, depth, (dPtr, dDt, dSh) =>
          withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
            withInputBuffer(mod, pose, (pPtr, pDt, pSh) =>
              withOptionalInputBuffer(mod, rgb, (rgbPtr, rgbDt, rgbSh, rgbArr) => {
                handle.integrate(
                  dPtr, dDt, dSh,
                  kPtr, kDt, kSh,
                  pPtr, pDt, pSh,
                  rgbPtr, rgbDt, rgbSh,
                  rgbArr !== null,
                  depth_scale,
                  depth_trunc,
                );
              }),
            ),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    extract_mesh(): [NDArray, NDArray, NDArray] | [NDArray, NDArray, NDArray, NDArray] {
      const handle = getAliveHandle(this, 'TSDFVolume');
      try {
        const out = readOutputArrayList(mod, handle.extractMesh());
        return out.length >= 4 ? [out[0], out[1], out[2], out[3]] : [out[0], out[1], out[2]];
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    extract_surface_mesh(): [NDArray, NDArray, NDArray] | [NDArray, NDArray, NDArray, NDArray] {
      return this.extract_mesh();
    }

    extract_point_cloud(): NDArray {
      const handle = getAliveHandle(this, 'TSDFVolume');
      try {
        return readOutputArray(mod, handle.extractPointCloud());
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get num_blocks(): number {
      return getAliveHandle(this, 'TSDFVolume').numBlocks();
    }

    get isDisposed(): boolean {
      const st = handleStates.get(this);
      return !st || st.disposed;
    }

    dispose(): void {
      disposeHandle(this);
    }

    delete(): void {
      this.dispose();
    }
  }

  class MeshBVH {
    constructor(verts: ArrayInput, faces: ArrayInput) {
      try {
        const handle = withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
          withInputBuffer(mod, faces, (fPtr, fDt, fSh) =>
            new wasm.WasmMeshBVH(vPtr, vDt, vSh, fPtr, fDt, fSh),
          ),
        );
        handleStates.set(this, { handle, disposed: false });
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    intersect_rays(origins: ArrayInput, directions: ArrayInput): [NDArray, NDArray, NDArray, NDArray] {
      const handle = getAliveHandle(this, 'MeshBVH') as WasmMeshBVHHandle;
      try {
        const out = withInputBuffer(mod, origins, (oPtr, oDt, oSh) =>
          withInputBuffer(mod, directions, (dPtr, dDt, dSh) =>
            readOutputArrayList(mod, handle.intersectRays(oPtr, oDt, oSh, dPtr, dDt, dSh)),
          ),
        );
        return [out[0], out[1], out[2], out[3]];
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    closest_points(queries: ArrayInput): [NDArray, NDArray, NDArray, NDArray] {
      const handle = getAliveHandle(this, 'MeshBVH') as WasmMeshBVHHandle;
      try {
        const out = withInputBuffer(mod, queries, (qPtr, qDt, qSh) =>
          readOutputArrayList(mod, handle.closestPoints(qPtr, qDt, qSh)),
        );
        return [out[0], out[1], out[2], out[3]];
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    signed_distance(queries: ArrayInput): NDArray {
      const handle = getAliveHandle(this, 'MeshBVH') as WasmMeshBVHHandle;
      try {
        return withInputBuffer(mod, queries, (qPtr, qDt, qSh) =>
          readOutputArray(mod, handle.signedDistance(qPtr, qDt, qSh)),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get isDisposed(): boolean {
      const st = handleStates.get(this);
      return !st || st.disposed;
    }

    dispose(): void {
      disposeHandle(this);
    }

    destroy(): void {
      this.dispose();
    }

    delete(): void {
      this.dispose();
    }
  }

  function voxel_downsample(
    points: ArrayInput,
    voxel_size: number,
    options: VoxelDownsampleOptions = {},
  ): NDArray | [NDArray, NDArray] | [NDArray, NDArray, NDArray] {
    const hasNormals = options.normals !== undefined && options.normals !== null;
    const hasColors = options.colors !== undefined && options.colors !== null;
    try {
      const out = withInputBuffer(mod, points, (ptsPtr, ptsDt, ptsSh) =>
        withOptionalInputBuffer(mod, options.normals, (nrmPtr, nrmDt, nrmSh) =>
          withOptionalInputBuffer(mod, options.colors, (clrPtr, clrDt, clrSh) =>
            readOutputArrayList(
              mod,
              mod.vision3d_voxel_downsample(
                ptsPtr, ptsDt, ptsSh,
                voxel_size,
                nrmPtr, nrmDt, nrmSh, hasNormals,
                clrPtr, clrDt, clrSh, hasColors,
              ),
            ),
          ),
        ),
      );
      if (!hasNormals && !hasColors) return out[0];
      if (hasNormals && hasColors) return [out[0], out[1], out[2]];
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function remove_statistical_outliers(
    points: ArrayInput,
    nb_neighbors = 20,
    std_ratio = 2.0,
  ): [NDArray, NDArray] {
    try {
      const out = withInputBuffer(mod, points, (ptr, dt, sh) =>
        readOutputArrayList(
          mod,
          mod.vision3d_remove_statistical_outliers(ptr, dt, sh, nb_neighbors, std_ratio),
        ),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function remove_radius_outliers(
    points: ArrayInput,
    nb_points = 8,
    radius = 0.05,
  ): [NDArray, NDArray] {
    try {
      const out = withInputBuffer(mod, points, (ptr, dt, sh) =>
        readOutputArrayList(
          mod,
          mod.vision3d_remove_radius_outliers(ptr, dt, sh, nb_points, radius),
        ),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function estimate_normals(
    points: ArrayInput,
    options: EstimateNormalsOptions = {},
  ): NDArray {
    const hasRadius = options.radius !== undefined && options.radius !== null;
    const radius = hasRadius ? Number(options.radius) : -1.0;
    const maxNn = options.max_nn ?? 30;
    const orientConsistent = options.orient_consistent ?? false;
    const kMst = options.k_mst ?? 15;
    try {
      return withInputBuffer(mod, points, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.vision3d_estimate_normals(
            ptr, dt, sh,
            hasRadius, radius,
            maxNn, orientConsistent, kMst,
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function icp_point_to_point(
    source: ArrayInput,
    target: ArrayInput,
    options: IcpPointToPointOptions = {},
  ): IcpResult {
    const hasInit = options.init_transform !== undefined && options.init_transform !== null;
    const maxCorrDist = options.max_correspondence_distance ?? 1.0;
    const maxIters = options.max_iters ?? 50;
    const tolerance = options.tolerance ?? 1e-8;
    const robustLoss = options.robust_loss ?? 'linear';
    const robustScale = options.robust_scale ?? 1.0;
    try {
      return withInputBuffer(mod, source, (srcPtr, srcDt, srcSh) =>
        withInputBuffer(mod, target, (tgtPtr, tgtDt, tgtSh) =>
          withOptionalInputBuffer(mod, options.init_transform, (initPtr, initDt, initSh) =>
            readIcpResult(
              mod,
              mod.vision3d_icp_point_to_point(
                srcPtr, srcDt, srcSh,
                tgtPtr, tgtDt, tgtSh,
                initPtr, initDt, initSh, hasInit,
                maxCorrDist, maxIters, tolerance, robustLoss, robustScale,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function icp_point_to_plane(
    source: ArrayInput,
    target: ArrayInput,
    target_normals: ArrayInput,
    options: IcpPointToPlaneOptions = {},
  ): IcpResult {
    const hasInit = options.init_transform !== undefined && options.init_transform !== null;
    const maxCorrDist = options.max_correspondence_distance ?? 1.0;
    const maxIters = options.max_iters ?? 50;
    const tolerance = options.tolerance ?? 1e-8;
    const robustLoss = options.robust_loss ?? 'huber';
    const robustScale = options.robust_scale ?? 0.1;
    try {
      return withInputBuffer(mod, source, (srcPtr, srcDt, srcSh) =>
        withInputBuffer(mod, target, (tgtPtr, tgtDt, tgtSh) =>
          withInputBuffer(mod, target_normals, (nrmPtr, nrmDt, nrmSh) =>
            withOptionalInputBuffer(mod, options.init_transform, (initPtr, initDt, initSh) =>
              readIcpResult(
                mod,
                mod.vision3d_icp_point_to_plane(
                  srcPtr, srcDt, srcSh,
                  tgtPtr, tgtDt, tgtSh,
                  nrmPtr, nrmDt, nrmSh,
                  initPtr, initDt, initSh, hasInit,
                  maxCorrDist, maxIters, tolerance, robustLoss, robustScale,
                ),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function mesh_volume(verts: ArrayInput, faces: ArrayInput): number {
    try {
      return withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
        withInputBuffer(mod, faces, (fPtr, fDt, fSh) =>
          Number(mod.vision3d_mesh_volume(vPtr, vDt, vSh, fPtr, fDt, fSh)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function mesh_normals(verts: ArrayInput, faces: ArrayInput): [NDArray, NDArray] {
    try {
      const out = withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
        withInputBuffer(mod, faces, (fPtr, fDt, fSh) =>
          readOutputArrayList(mod, mod.vision3d_mesh_normals(vPtr, vDt, vSh, fPtr, fDt, fSh)),
        ),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function mesh_decimate_qem(
    verts: ArrayInput,
    faces: ArrayInput,
    target_faces: number,
    boundaryWeightOrOpts: number | MeshDecimateQemOptions = {},
  ): [NDArray, NDArray] {
    const boundary_weight = isOptionsObject(boundaryWeightOrOpts)
      ? (boundaryWeightOrOpts.boundary_weight ?? 10.0)
      : boundaryWeightOrOpts;
    if (!Number.isInteger(target_faces) || target_faces < 0) {
      throw new Error('target_faces must be a non-negative integer');
    }
    try {
      const out = withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
        withInputBuffer(mod, faces, (fPtr, fDt, fSh) =>
          readOutputArrayList(
            mod,
            mod.vision3d_mesh_decimate_qem(vPtr, vDt, vSh, fPtr, fDt, fSh, target_faces | 0, boundary_weight),
          ),
        ),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function mesh_smooth_taubin(
    verts: ArrayInput,
    faces: ArrayInput,
    itersOrOpts: number | MeshSmoothTaubinOptions = {},
    lam = 0.5,
    mu = -0.53,
  ): NDArray {
    let iterations = 10;
    if (isOptionsObject(itersOrOpts)) {
      iterations = itersOrOpts.iterations ?? 10;
      lam = itersOrOpts.lam ?? 0.5;
      mu = itersOrOpts.mu ?? -0.53;
    } else {
      iterations = itersOrOpts;
    }
    try {
      return withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
        withInputBuffer(mod, faces, (fPtr, fDt, fSh) =>
          readOutputArray(
            mod,
            mod.vision3d_mesh_smooth_taubin(vPtr, vDt, vSh, fPtr, fDt, fSh, iterations | 0, lam, mu),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function readMeshSourceBytes(source: string | Uint8Array | ArrayBuffer | ArrayInput): ArrayInput {
    if (source instanceof Uint8Array) {
      return new NDArray(source, [source.length], 'uint8');
    }
    if (source instanceof ArrayBuffer) {
      const bytes = new Uint8Array(source);
      return new NDArray(bytes, [bytes.length], 'uint8');
    }
    if (typeof source === 'string') {
      if (source.startsWith('ply\n') || source.startsWith('ply\r\n')) {
        const bytes = new TextEncoder().encode(source);
        return new NDArray(bytes, [bytes.length], 'uint8');
      }
      const vfs = virtualFiles.get(source);
      if (vfs) {
        return new NDArray(vfs, [vfs.length], 'uint8');
      }
      const fs = getNodeBuiltin<typeof import('node:fs')>('node:fs');
      if (fs) {
        const buf = fs.readFileSync(source);
        const bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
        return new NDArray(bytes, [bytes.length], 'uint8');
      }
      throw new Error(`Cannot read PLY file '${source}' in this environment; pass Uint8Array or write to virtual path first`);
    }
    return source;
  }

  function read_ply(source: string | Uint8Array | ArrayBuffer | ArrayInput): PlyMeshData {
    const input = readMeshSourceBytes(source);
    try {
      const res = withInputBuffer(mod, input, (ptr, dt, sh) =>
        mod.vision3d_read_ply_bytes(ptr, dt, sh),
      );
      try {
        return {
          verts: readOutputArray(mod, res.verts),
          faces: readOutputArray(mod, res.faces),
          normals: res.has_normals ? readOutputArray(mod, res.normals) : null,
          colors: res.has_colors ? readOutputArray(mod, res.colors) : null,
        };
      } finally {
        res.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function write_ply(
    path_or_none: string | null | undefined,
    verts: ArrayInput,
    options: WritePlyOptions = {},
  ): Uint8Array | void {
    const {
      faces = null,
      normals = null,
      colors = null,
      binary = true,
    } = options;
    let encoded: NDArray;
    try {
      encoded = withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
        withOptionalInputBuffer(mod, faces, (fPtr, fDt, fSh, fArr) =>
          withOptionalInputBuffer(mod, normals, (nPtr, nDt, nSh, nArr) =>
            withOptionalInputBuffer(mod, colors, (cPtr, cDt, cSh, cArr) =>
              readOutputArray(
                mod,
                mod.vision3d_write_ply_bytes(
                  vPtr, vDt, vSh,
                  fPtr, fDt, fSh, fArr !== null,
                  nPtr, nDt, nSh, nArr !== null,
                  cPtr, cDt, cSh, cArr !== null,
                  Boolean(binary),
                ),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
    const bytes = new Uint8Array(encoded.data as Uint8Array);
    if (path_or_none === null || path_or_none === undefined) {
      return bytes;
    }
    const fs = getNodeBuiltin<typeof import('node:fs')>('node:fs');
    if (fs && !path_or_none.startsWith('mem://')) {
      fs.writeFileSync(path_or_none, bytes);
    } else {
      virtualFiles.set(path_or_none, bytes);
    }
  }

  function readObjSourceText(source: string | Uint8Array | ArrayBuffer): string {
    if (source instanceof Uint8Array || source instanceof ArrayBuffer) {
      return new TextDecoder().decode(source);
    }
    if (typeof source !== 'string') {
      throw new TypeError('read_obj source must be a string, Uint8Array, or ArrayBuffer');
    }
    const hasNewline = source.includes('\n') || source.includes('\r');
    if (!hasNewline && source.length > 0) {
      const vfs = virtualFiles.get(source);
      if (vfs) {
        return new TextDecoder().decode(vfs);
      }
      const fs = getNodeBuiltin<typeof import('node:fs')>('node:fs');
      if (fs && (fs.existsSync(source) || source.toLowerCase().endsWith('.obj'))) {
        return fs.readFileSync(source, 'utf8');
      }
      if (source.toLowerCase().endsWith('.obj')) {
        throw new Error(`Cannot read OBJ file '${source}' in this environment; pass OBJ text or Uint8Array`);
      }
    }
    return source;
  }

  function read_obj(source: string | Uint8Array | ArrayBuffer): ObjMeshData {
    const text = readObjSourceText(source);
    try {
      const res = mod.vision3d_read_obj_str(text);
      try {
        return {
          verts: readOutputArray(mod, res.verts),
          faces: readOutputArray(mod, res.faces),
          normals: res.has_normals ? readOutputArray(mod, res.normals) : null,
        };
      } finally {
        res.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function write_obj(
    path_or_none: string | null | undefined,
    verts: ArrayInput,
    faces: ArrayInput,
    normalsOrOpts: ArrayInput | WriteObjOptions | null = {},
  ): string | void {
    const normals = isOptionsObject(normalsOrOpts)
      ? ((normalsOrOpts as WriteObjOptions).normals ?? null)
      : normalsOrOpts;
    let text: string;
    try {
      text = withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
        withInputBuffer(mod, faces, (fPtr, fDt, fSh) =>
          withOptionalInputBuffer(mod, normals, (nPtr, nDt, nSh, nArr) =>
            String(
              mod.vision3d_write_obj_str(
                vPtr, vDt, vSh,
                fPtr, fDt, fSh,
                nPtr, nDt, nSh,
                nArr !== null,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
    if (path_or_none === null || path_or_none === undefined) {
      return text;
    }
    const fs = getNodeBuiltin<typeof import('node:fs')>('node:fs');
    if (fs && !path_or_none.startsWith('mem://')) {
      fs.writeFileSync(path_or_none, text, 'utf8');
    } else {
      virtualFiles.set(path_or_none, new TextEncoder().encode(text));
    }
  }

  function poisson_surface_reconstruction(
    points: ArrayInput,
    normals: ArrayInput,
    depthOrOpts: number | PoissonSurfaceReconstructionOptions = 6,
    point_weight = 4.0,
    scale = 1.1,
  ): [NDArray, NDArray, NDArray] {
    let depth = 6;
    if (isOptionsObject(depthOrOpts)) {
      depth = depthOrOpts.depth ?? 6;
      point_weight = depthOrOpts.point_weight ?? point_weight;
      scale = depthOrOpts.scale ?? scale;
    } else {
      depth = depthOrOpts;
    }
    try {
      const out = withInputBuffer(mod, points, (ptsPtr, ptsDt, ptsSh) =>
        withInputBuffer(mod, normals, (nrmPtr, nrmDt, nrmSh) =>
          readOutputArrayList(
            mod,
            mod.vision3d_poisson_surface_reconstruction(
              ptsPtr, ptsDt, ptsSh,
              nrmPtr, nrmDt, nrmSh,
              depth | 0,
              point_weight,
              scale,
            ),
          ),
        ),
      );
      return [out[0], out[1], out[2]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function ball_pivoting_mesh(
    points: ArrayInput,
    normals: ArrayInput,
    radii: ArrayInput,
  ): [NDArray, NDArray] {
    try {
      const out = withInputBuffer(mod, points, (ptsPtr, ptsDt, ptsSh) =>
        withInputBuffer(mod, normals, (nrmPtr, nrmDt, nrmSh) =>
          withInputBuffer(mod, radii, (radPtr, radDt, radSh) =>
            readOutputArrayList(
              mod,
              mod.vision3d_ball_pivoting_mesh(
                ptsPtr, ptsDt, ptsSh,
                nrmPtr, nrmDt, nrmSh,
                radPtr, radDt, radSh,
              ),
            ),
          ),
        ),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function patchmatch_mvs(
    images: ArrayInput | ArrayInput[],
    intrinsics: ArrayInput,
    poses: ArrayInput,
    depth_min: number,
    depth_max: number,
    refIndexOrOpts: number | PatchMatchMvsOptions = 0,
    window_radius = 3,
    iterations = 3,
    geometric_consistency = true,
  ): [NDArray, NDArray, NDArray] {
    let ref_index = 0;
    if (isOptionsObject(refIndexOrOpts)) {
      ref_index = refIndexOrOpts.ref_index ?? 0;
      window_radius = refIndexOrOpts.window_radius ?? window_radius;
      iterations = refIndexOrOpts.iterations ?? iterations;
      geometric_consistency = refIndexOrOpts.geometric_consistency ?? geometric_consistency;
    } else {
      ref_index = refIndexOrOpts;
    }
    const stackedImages = stackImageSequence(images);
    try {
      const out = withInputBuffer(mod, stackedImages, (imgPtr, imgDt, imgSh) =>
        withInputBuffer(mod, intrinsics, (kPtr, kDt, kSh) =>
          withInputBuffer(mod, poses, (pPtr, pDt, pSh) =>
            readOutputArrayList(
              mod,
              mod.vision3d_patchmatch_mvs(
                imgPtr, imgDt, imgSh,
                kPtr, kDt, kSh,
                pPtr, pDt, pSh,
                depth_min,
                depth_max,
                ref_index | 0,
                window_radius | 0,
                iterations | 0,
                Boolean(geometric_consistency),
              ),
            ),
          ),
        ),
      );
      return [out[0], out[1], out[2]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function compute_fpfh(
    points: ArrayInput,
    normals: ArrayInput,
    radiusOrOpts: number | ComputeFpfhOptions = 0.05,
    max_nn = 100,
  ): NDArray {
    let radius = 0.05;
    if (isPlainOptionsObject(radiusOrOpts)) {
      radius = radiusOrOpts.radius ?? 0.05;
      max_nn = radiusOrOpts.max_nn ?? max_nn;
    } else {
      radius = radiusOrOpts;
    }
    if (!Number.isInteger(max_nn) || max_nn < 1) {
      throw new Error('max_nn must be an integer >= 1');
    }
    try {
      return withInputBuffer(mod, points, (ptsPtr, ptsDt, ptsSh) =>
        withInputBuffer(mod, normals, (nrmPtr, nrmDt, nrmSh) =>
          readOutputArray(
            mod,
            wasm.vision3d_compute_fpfh(
              ptsPtr, ptsDt, ptsSh,
              nrmPtr, nrmDt, nrmSh,
              radius,
              max_nn | 0,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function register_global_ransac(
    source: ArrayInput,
    target: ArrayInput,
    source_fpfh: ArrayInput,
    target_fpfh: ArrayInput,
    distOrOpts: number | RegisterGlobalRansacOptions = 0.05,
    ransac_n = 3,
    max_iterations = 4000,
    mutual_filter = true,
    seed = 0,
  ): IcpResult {
    let distance_threshold = 0.05;
    if (isPlainOptionsObject(distOrOpts)) {
      distance_threshold = distOrOpts.distance_threshold ?? 0.05;
      ransac_n = distOrOpts.ransac_n ?? ransac_n;
      max_iterations = distOrOpts.max_iterations ?? max_iterations;
      mutual_filter = distOrOpts.mutual_filter ?? mutual_filter;
      seed = distOrOpts.seed ?? seed;
    } else {
      distance_threshold = distOrOpts;
    }
    if (!Number.isInteger(ransac_n) || ransac_n < 3) {
      throw new Error('ransac_n must be an integer >= 3');
    }
    if (!Number.isInteger(max_iterations) || max_iterations < 0) {
      throw new Error('max_iterations must be a non-negative integer');
    }
    try {
      return withInputBuffer(mod, source, (srcPtr, srcDt, srcSh) =>
        withInputBuffer(mod, target, (tgtPtr, tgtDt, tgtSh) =>
          withInputBuffer(mod, source_fpfh, (sfPtr, sfDt, sfSh) =>
            withInputBuffer(mod, target_fpfh, (tfPtr, tfDt, tfSh) =>
              readIcpResult(
                mod,
                wasm.vision3d_register_global_ransac(
                  srcPtr, srcDt, srcSh,
                  tgtPtr, tgtDt, tgtSh,
                  sfPtr, sfDt, sfSh,
                  tfPtr, tfDt, tfSh,
                  distance_threshold,
                  ransac_n | 0,
                  max_iterations | 0,
                  Boolean(mutual_filter),
                  seed,
                ),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function colored_icp(
    source: ArrayInput,
    target: ArrayInput,
    source_colors: ArrayInput,
    target_colors: ArrayInput,
    maxDistOrOpts: number | ColoredIcpOptions = 0.05,
    initOrOpts: ArrayInput | ColoredIcpOptions | null = null,
    lambda_geometric = 0.968,
    max_iterations = 50,
    relative_fitness = 1e-6,
    relative_rmse = 1e-6,
    source_normals: ArrayInput | null = null,
    target_normals: ArrayInput | null = null,
  ): IcpResult {
    let max_correspondence_distance = 0.05;
    let init: ArrayInput | null = null;
    if (isPlainOptionsObject(maxDistOrOpts)) {
      const opts = maxDistOrOpts as ColoredIcpOptions;
      max_correspondence_distance = opts.max_correspondence_distance ?? 0.05;
      init = opts.init ?? null;
      lambda_geometric = opts.lambda_geometric ?? lambda_geometric;
      max_iterations = opts.max_iterations ?? max_iterations;
      relative_fitness = opts.relative_fitness ?? relative_fitness;
      relative_rmse = opts.relative_rmse ?? relative_rmse;
      source_normals = opts.source_normals ?? source_normals;
      target_normals = opts.target_normals ?? target_normals;
    } else {
      max_correspondence_distance = maxDistOrOpts;
      if (isPlainOptionsObject(initOrOpts)) {
        const opts = initOrOpts as ColoredIcpOptions;
        init = opts.init ?? null;
        lambda_geometric = opts.lambda_geometric ?? lambda_geometric;
        max_iterations = opts.max_iterations ?? max_iterations;
        relative_fitness = opts.relative_fitness ?? relative_fitness;
        relative_rmse = opts.relative_rmse ?? relative_rmse;
        source_normals = opts.source_normals ?? source_normals;
        target_normals = opts.target_normals ?? target_normals;
      } else {
        init = initOrOpts;
      }
    }
    if (!Number.isInteger(max_iterations) || max_iterations < 0) {
      throw new Error('max_iterations must be a non-negative integer');
    }
    try {
      return withInputBuffer(mod, source, (srcPtr, srcDt, srcSh) =>
        withInputBuffer(mod, target, (tgtPtr, tgtDt, tgtSh) =>
          withInputBuffer(mod, source_colors, (scPtr, scDt, scSh) =>
            withInputBuffer(mod, target_colors, (tcPtr, tcDt, tcSh) =>
              withOptionalInputBuffer(mod, init, (initPtr, initDt, initSh, initArr) =>
                withOptionalInputBuffer(mod, source_normals, (snPtr, snDt, snSh, snArr) =>
                  withOptionalInputBuffer(mod, target_normals, (tnPtr, tnDt, tnSh, tnArr) =>
                    readIcpResult(
                      mod,
                      wasm.vision3d_colored_icp(
                        srcPtr, srcDt, srcSh,
                        tgtPtr, tgtDt, tgtSh,
                        scPtr, scDt, scSh,
                        tcPtr, tcDt, tcSh,
                        max_correspondence_distance,
                        initPtr, initDt, initSh, initArr !== null,
                        lambda_geometric,
                        max_iterations | 0,
                        relative_fitness,
                        relative_rmse,
                        snPtr, snDt, snSh, snArr !== null,
                        tnPtr, tnDt, tnSh, tnArr !== null,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function register_ndt(
    source: ArrayInput,
    target: ArrayInput,
    resolutionOrOpts: number | RegisterNdtOptions = 0.5,
    initOrOpts: ArrayInput | RegisterNdtOptions | null = null,
    max_iterations = 35,
    step_size = 0.1,
    outlier_ratio = 0.55,
    relative_eps = 1e-6,
  ): IcpResult {
    let resolution = 0.5;
    let init: ArrayInput | null = null;
    if (isPlainOptionsObject(resolutionOrOpts)) {
      const opts = resolutionOrOpts as RegisterNdtOptions;
      resolution = opts.resolution ?? 0.5;
      init = opts.init ?? null;
      max_iterations = opts.max_iterations ?? max_iterations;
      step_size = opts.step_size ?? step_size;
      outlier_ratio = opts.outlier_ratio ?? outlier_ratio;
      relative_eps = opts.relative_eps ?? relative_eps;
    } else {
      resolution = resolutionOrOpts;
      if (isPlainOptionsObject(initOrOpts)) {
        const opts = initOrOpts as RegisterNdtOptions;
        init = opts.init ?? null;
        max_iterations = opts.max_iterations ?? max_iterations;
        step_size = opts.step_size ?? step_size;
        outlier_ratio = opts.outlier_ratio ?? outlier_ratio;
        relative_eps = opts.relative_eps ?? relative_eps;
      } else {
        init = initOrOpts;
      }
    }
    if (!Number.isInteger(max_iterations) || max_iterations < 0) {
      throw new Error('max_iterations must be a non-negative integer');
    }
    try {
      return withInputBuffer(mod, source, (srcPtr, srcDt, srcSh) =>
        withInputBuffer(mod, target, (tgtPtr, tgtDt, tgtSh) =>
          withOptionalInputBuffer(mod, init, (initPtr, initDt, initSh, initArr) =>
            readIcpResult(
              mod,
              wasm.vision3d_register_ndt(
                srcPtr, srcDt, srcSh,
                tgtPtr, tgtDt, tgtSh,
                resolution,
                initPtr, initDt, initSh, initArr !== null,
                max_iterations | 0,
                step_size,
                outlier_ratio,
                relative_eps,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function mesh_geodesic_distance(
    verts: ArrayInput,
    faces: ArrayInput,
    source_vertices: ArrayInput,
    timeScaleOrOpts: number | MeshGeodesicDistanceOptions = 1.0,
  ): NDArray {
    const time_scale = isPlainOptionsObject(timeScaleOrOpts)
      ? (timeScaleOrOpts.time_scale ?? 1.0)
      : timeScaleOrOpts;
    try {
      return withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
        withInputBuffer(mod, faces, (fPtr, fDt, fSh) =>
          withInputBuffer(mod, source_vertices, (sPtr, sDt, sSh) =>
            readOutputArray(
              mod,
              wasm.vision3d_mesh_geodesic_distance(
                vPtr, vDt, vSh,
                fPtr, fDt, fSh,
                sPtr, sDt, sSh,
                time_scale,
              ),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function mesh_remesh_isotropic(
    verts: ArrayInput,
    faces: ArrayInput,
    target_edge_length: number,
    itersOrOpts: number | MeshRemeshIsotropicOptions = 5,
    project_to_surface = true,
  ): [NDArray, NDArray] {
    let iterations = 5;
    if (isPlainOptionsObject(itersOrOpts)) {
      iterations = itersOrOpts.iterations ?? 5;
      project_to_surface = itersOrOpts.project_to_surface ?? project_to_surface;
    } else {
      iterations = itersOrOpts;
    }
    if (!Number.isInteger(iterations) || iterations < 0) {
      throw new Error('iterations must be a non-negative integer');
    }
    try {
      const out = withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
        withInputBuffer(mod, faces, (fPtr, fDt, fSh) =>
          readOutputArrayList(
            mod,
            wasm.vision3d_mesh_remesh_isotropic(
              vPtr, vDt, vSh,
              fPtr, fDt, fSh,
              target_edge_length,
              iterations | 0,
              Boolean(project_to_surface),
            ),
          ),
        ),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function mesh_fill_holes(
    verts: ArrayInput,
    faces: ArrayInput,
    maxEdgesOrOpts: number | MeshFillHolesOptions = 64,
  ): [NDArray, NDArray] {
    const max_boundary_edges = isPlainOptionsObject(maxEdgesOrOpts)
      ? (maxEdgesOrOpts.max_boundary_edges ?? 64)
      : maxEdgesOrOpts;
    if (!Number.isInteger(max_boundary_edges) || max_boundary_edges < 0) {
      throw new Error('max_boundary_edges must be a non-negative integer');
    }
    try {
      const out = withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
        withInputBuffer(mod, faces, (fPtr, fDt, fSh) =>
          readOutputArrayList(
            mod,
            wasm.vision3d_mesh_fill_holes(
              vPtr, vDt, vSh,
              fPtr, fDt, fSh,
              max_boundary_edges | 0,
            ),
          ),
        ),
      );
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function mesh_parameterize_lscm(
    verts: ArrayInput,
    faces: ArrayInput,
  ): NDArray {
    try {
      return withInputBuffer(mod, verts, (vPtr, vDt, vSh) =>
        withInputBuffer(mod, faces, (fPtr, fDt, fSh) =>
          readOutputArray(
            mod,
            wasm.vision3d_mesh_parameterize_lscm(vPtr, vDt, vSh, fPtr, fDt, fSh),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function rasterize_gaussians_3d(
    means: ArrayInput,
    scales: ArrayInput,
    quats: ArrayInput,
    opacities: ArrayInput,
    colors: ArrayInput,
    viewmat: ArrayInput,
    K: ArrayInput,
    height: number,
    width: number,
    bgColorOrOpts: ArrayInput | RasterizeGaussians3dOptions = [0, 0, 0],
    near_plane = 0.05,
    eps2d = 0.3,
  ): [NDArray, NDArray, NDArray, NDArray] {
    let bg_color: ArrayInput = [0, 0, 0];
    if (isPlainOptionsObject(bgColorOrOpts)) {
      const opts = bgColorOrOpts as RasterizeGaussians3dOptions;
      bg_color = opts.bg_color ?? [0, 0, 0];
      near_plane = opts.near_plane ?? near_plane;
      eps2d = opts.eps2d ?? eps2d;
    } else {
      bg_color = bgColorOrOpts;
    }
    const [bgR, bgG, bgB] = parseBgColor(bg_color);
    try {
      const out = withInputBuffer(mod, means, (mPtr, mDt, mSh) =>
        withInputBuffer(mod, scales, (sPtr, sDt, sSh) =>
          withInputBuffer(mod, quats, (qPtr, qDt, qSh) =>
            withInputBuffer(mod, opacities, (oPtr, oDt, oSh) =>
              withInputBuffer(mod, colors, (cPtr, cDt, cSh) =>
                withInputBuffer(mod, viewmat, (vPtr, vDt, vSh) =>
                  withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
                    readOutputArrayList(
                      mod,
                      wasm.vision3d_rasterize_gaussians_3d(
                        mPtr, mDt, mSh,
                        sPtr, sDt, sSh,
                        qPtr, qDt, qSh,
                        oPtr, oDt, oSh,
                        cPtr, cDt, cSh,
                        vPtr, vDt, vSh,
                        kPtr, kDt, kSh,
                        height | 0,
                        width | 0,
                        bgR,
                        bgG,
                        bgB,
                        near_plane,
                        eps2d,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      return [out[0], out[1], out[2], out[3]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function rasterize_gaussians_3d_backward(
    means: ArrayInput,
    scales: ArrayInput,
    quats: ArrayInput,
    opacities: ArrayInput,
    colors: ArrayInput,
    viewmat: ArrayInput,
    K: ArrayInput,
    height: number,
    width: number,
    d_image: ArrayInput | null,
    dDepthOrOpts: ArrayInput | RasterizeGaussians3dBackwardOptions | null = null,
    d_alpha: ArrayInput | null = null,
    bgColorOrOpts: ArrayInput | RasterizeGaussians3dOptions = [0, 0, 0],
    near_plane = 0.05,
    eps2d = 0.3,
  ): [NDArray, NDArray, NDArray, NDArray, NDArray] {
    let d_depth: ArrayInput | null = null;
    let bg_color: ArrayInput = [0, 0, 0];
    if (isPlainOptionsObject(dDepthOrOpts)) {
      const opts = dDepthOrOpts as RasterizeGaussians3dBackwardOptions;
      d_depth = opts.d_depth ?? null;
      d_alpha = opts.d_alpha ?? d_alpha;
      bg_color = opts.bg_color ?? bg_color;
      near_plane = opts.near_plane ?? near_plane;
      eps2d = opts.eps2d ?? eps2d;
    } else {
      d_depth = dDepthOrOpts;
      if (isPlainOptionsObject(bgColorOrOpts)) {
        const opts = bgColorOrOpts as RasterizeGaussians3dOptions;
        bg_color = opts.bg_color ?? bg_color;
        near_plane = opts.near_plane ?? near_plane;
        eps2d = opts.eps2d ?? eps2d;
      } else {
        bg_color = bgColorOrOpts;
      }
    }
    const [bgR, bgG, bgB] = parseBgColor(bg_color);
    try {
      const out = withInputBuffer(mod, means, (mPtr, mDt, mSh) =>
        withInputBuffer(mod, scales, (sPtr, sDt, sSh) =>
          withInputBuffer(mod, quats, (qPtr, qDt, qSh) =>
            withInputBuffer(mod, opacities, (oPtr, oDt, oSh) =>
              withInputBuffer(mod, colors, (cPtr, cDt, cSh) =>
                withInputBuffer(mod, viewmat, (vPtr, vDt, vSh) =>
                  withInputBuffer(mod, K, (kPtr, kDt, kSh) =>
                    withOptionalInputBuffer(mod, d_image, (diPtr, diDt, diSh, diArr) =>
                      withOptionalInputBuffer(mod, d_depth, (ddPtr, ddDt, ddSh, ddArr) =>
                        withOptionalInputBuffer(mod, d_alpha, (daPtr, daDt, daSh, daArr) =>
                          readOutputArrayList(
                            mod,
                            wasm.vision3d_rasterize_gaussians_3d_backward(
                              mPtr, mDt, mSh,
                              sPtr, sDt, sSh,
                              qPtr, qDt, qSh,
                              oPtr, oDt, oSh,
                              cPtr, cDt, cSh,
                              vPtr, vDt, vSh,
                              kPtr, kDt, kSh,
                              height | 0,
                              width | 0,
                              diPtr, diDt, diSh, diArr !== null,
                              ddPtr, ddDt, ddSh, ddArr !== null,
                              daPtr, daDt, daSh, daArr !== null,
                              bgR,
                              bgG,
                              bgB,
                              near_plane,
                              eps2d,
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      return [out[0], out[1], out[2], out[3], out[4]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    IcpResult,
    MeshBVH,
    TSDFVolume,
    ball_pivoting_mesh,
    colored_icp,
    compute_fpfh,
    estimate_normals,
    icp_point_to_plane,
    icp_point_to_point,
    mesh_decimate_qem,
    mesh_fill_holes,
    mesh_geodesic_distance,
    mesh_normals,
    mesh_parameterize_lscm,
    mesh_remesh_isotropic,
    mesh_smooth_taubin,
    mesh_volume,
    patchmatch_mvs,
    poisson_surface_reconstruction,
    rasterize_gaussians_3d,
    rasterize_gaussians_3d_backward,
    read_obj,
    read_ply,
    register_global_ransac,
    register_ndt,
    remove_radius_outliers,
    remove_statistical_outliers,
    voxel_downsample,
    write_obj,
    write_ply,
  };
}

export type Vision3DModule = ReturnType<typeof createVision3DModule>;
