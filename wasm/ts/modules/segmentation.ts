import {
  NDArray,
  allocTypedArray,
  asNDArray,
  readOutputArray,
  toVecDouble,
  createWasmCaller,
  withInputBuffer,
  withOptionalInputBuffer,
  withWasmInput,
  dtypeItemSize,
} from '../ndarray.js';
import { isOptionsObject } from '../helpers.js';
import { AnyTypedArray, SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export type GrabCutMode = 'auto' | 'init_with_rect' | 'init_with_mask' | 'eval';
export type HierarchyMethod = 'area' | 'volume' | 'dynamics';

export interface GrabCutOptions {
  iter_count?: number;
  mode?: GrabCutMode;
  bgd_model?: ArrayInput | null;
  fgd_model?: ArrayInput | null;
}

export interface AlphaExpansionOptions {
  max_iters?: number;
  init_labels?: ArrayInput | null;
}

export interface HierarchicalWatershedOptions {
  marker_or_weights?: ArrayInput | HierarchyMethod | null;
  method?: HierarchyMethod;
}

export interface UltrametricContourMapOptions {
  hierarchy_method?: HierarchyMethod;
}

export interface SnicOptions {
  n_segments?: number;
  compactness?: number;
  spacing?: number | readonly number[] | null;
  convert2lab?: boolean | null;
  mask?: ArrayInput | null;
  start_label?: number;
}

export interface LevelSetNarrowBandOptions {
  method?: 'chan_vese' | 'gac';
  max_iters?: number;
  mu?: number;
  lambda1?: number;
  lambda2?: number;
  dt?: number;
  reinit_interval?: number;
  tol?: number;
}

export class ArrayMap {
  readonly in_values: NDArray;
  readonly out_values: NDArray;
  private _denseCache: NDArray | null = null;

  constructor(in_values: NDArray, out_values: NDArray) {
    this.in_values = in_values;
    this.out_values = out_values;
  }

  get dtype() {
    return this.out_values.dtype;
  }

  get length(): number {
    let maxVal = -1;
    for (let i = 0; i < this.in_values.size; ++i) {
      const v = Number((this.in_values.data as any)[i]);
      if (v > maxVal) maxVal = v;
    }
    return maxVal + 1;
  }

  toArray(): NDArray {
    if (!this._denseCache) {
      const len = Math.max(0, this.length);
      const buf = allocTypedArray(this.out_values.dtype, len);
      const dst = buf as any;
      const keys = this.in_values.data as any;
      const vals = this.out_values.data as any;
      for (let i = 0; i < this.in_values.size; ++i) {
        const k = Number(keys[i]);
        if (k >= 0 && k < len) dst[k] = vals[i];
      }
      this._denseCache = new NDArray(buf, [len], this.out_values.dtype);
    }
    return this._denseCache;
  }

  map(index: number | ArrayInput): number | NDArray {
    const dense = this.toArray();
    if (typeof index === 'number') {
      return Number((dense.data as any)[index]);
    }
    const idxArr = asNDArray(index);
    const out = allocTypedArray(this.out_values.dtype, idxArr.size);
    const dst = out as any;
    const src = dense.data as any;
    const idxData = idxArr.data as any;
    for (let i = 0; i < idxArr.size; ++i) {
      dst[i] = src[Number(idxData[i])];
    }
    return new NDArray(out, idxArr.shape, this.out_values.dtype);
  }

  get(index: number): number {
    return this.map(index) as number;
  }
}

export function createSegmentationModule(mod: SlimCVWasmModule) {
  let morphCurvatureReverse = false;

  function nextCurvaturePhase(iterations: number, smoothing: number): boolean {
    if (!iterations || !smoothing) return false;
    const odd = ((iterations & 1) !== 0) && ((smoothing & 1) !== 0);
    const reverse = morphCurvatureReverse;
    if (odd) morphCurvatureReverse = !morphCurvatureReverse;
    return reverse;
  }

  const callWasm = createWasmCaller(mod);

  function active_contour(
    image: ArrayInput,
    snake: ArrayInput,
    alpha = 0.01,
    beta = 0.1,
    w_line = 0.0,
    w_edge = 1.0,
    gamma = 0.01,
    max_px_move = 1.0,
    max_num_iter = 2500,
    convergence = 0.1,
    options?: { boundary_condition?: 'periodic' | 'fixed' | 'free' | 'fixed-free' | 'free-fixed' | 'fixed-fixed' | 'free-free' },
  ): NDArray {
    const bc = options?.boundary_condition ?? 'periodic';
    return callWasm(() =>
      withInputBuffer(mod, image, (iptr, idt, ish) =>
        withInputBuffer(mod, snake, (sptr, sdt, ssh) =>
          readOutputArray(
            mod,
            mod.segmentation_active_contour(
              iptr, idt, ish, sptr, sdt, ssh,
              Number(alpha), Number(beta), Number(w_line), Number(w_edge),
              Number(gamma), Number(max_px_move), max_num_iter | 0, Number(convergence), bc,
            ),
          )
        )
      )
    );
  }

  function checkerboard_level_set(image_shape: readonly number[], square_size = 5): NDArray {
    return callWasm(() => {
      const shVec = toVecDouble(mod, image_shape);
      try {
        return readOutputArray(mod, mod.segmentation_checkerboard_level_set(shVec, Number(square_size)));
      } finally {
        shVec.delete();
      }
    });
  }

  function disk_level_set(
    image_shape: readonly number[],
    options?: { center?: readonly number[] | null; radius?: number | null },
  ): NDArray {
    const hasCenter = options?.center !== null && options?.center !== undefined;
    const hasRadius = options?.radius !== null && options?.radius !== undefined;
    return callWasm(() => {
      const shVec = toVecDouble(mod, image_shape);
      const cVec = toVecDouble(mod, hasCenter ? options!.center! : []);
      try {
        return readOutputArray(
          mod,
          mod.segmentation_disk_level_set(
            shVec, hasCenter, cVec, hasRadius, hasRadius ? Number(options!.radius) : 0.0,
          ),
        );
      } finally {
        cVec.delete();
        shVec.delete();
      }
    });
  }

  function chan_vese(
    image: ArrayInput,
    mu = 0.25,
    lambda1 = 1.0,
    lambda2 = 1.0,
    tol = 0.001,
    max_num_iter = 500,
    dt = 0.5,
    init_level_set: 'checkerboard' | 'disk' | 'small disk' | ArrayInput = 'checkerboard',
    extended_output = false,
  ): NDArray | [NDArray, NDArray, number[]] {
    const isStringInit = typeof init_level_set === 'string';
    const initMode = isStringInit ? init_level_set : '';
    const phiInput = isStringInit ? null : init_level_set;

    const res = callWasm(() =>
      withInputBuffer(mod, image, (iptr, idt, ish) =>
        withOptionalInputBuffer(mod, phiInput, (pptr, pdt, psh) => {
          const box = mod.segmentation_chan_vese(
            iptr, idt, ish, Number(mu), Number(lambda1), Number(lambda2),
            Number(tol), Math.trunc(max_num_iter), Number(dt), initMode,
            pptr, pdt, psh, Boolean(extended_output),
          );
          const seg = readOutputArray(mod, box.segmentation);
          const ls = readOutputArray(mod, box.levelSet);
          const energies: number[] = [];
          try {
            for (let i = 0; i < box.energies.size(); ++i) energies.push(box.energies.get(i));
          } finally {
            box.energies.delete();
          }
          return { seg, ls, energies };
        })
      )
    );
    return extended_output ? [res.seg, res.ls, res.energies] : res.seg;
  }

  function clear_border(
    labels: ArrayInput,
    buffer_size = 0,
    bgval = 0,
    mask: ArrayInput | null = null,
    options?: { out?: NDArray | null },
  ): NDArray {
    const outArr = callWasm(() =>
      withInputBuffer(mod, labels, (ptr, dt, sh) =>
        withOptionalInputBuffer(mod, mask, (mptr, mdt, msh) =>
          readOutputArray(
            mod,
            mod.segmentation_clear_border(ptr, dt, sh, buffer_size | 0, Number(bgval), mptr, mdt, msh),
          )
        )
      )
    );
    if (options?.out) {
      const dst = options.out;
      if (dst.size !== outArr.size) throw new Error('out array size mismatch');
      (dst.data as any).set(outArr.data as any);
      return dst;
    }
    return outArr;
  }

  function expand_labels(
    label_image: ArrayInput,
    distance = 1,
    spacing: number | readonly number[] = 1,
  ): NDArray {
    const arr = asNDArray(label_image);
    if (arr.shape.some(n => !Number.isInteger(n)) || arr.size * dtypeItemSize(arr.dtype) !== arr.data.byteLength) {
      throw new Error('label_image shape and dtype must match the input buffer');
    }
    const sp = typeof spacing === 'number'
      ? new Array<number>(arr.ndim).fill(spacing)
      : spacing;
    if (sp.length !== arr.ndim) throw new Error('spacing length must match label_image ndim');
    return callWasm(() =>
      withInputBuffer(mod, arr, (ptr, dt, sh) => {
        const spVec = toVecDouble(mod, sp);
        try {
          return readOutputArray(mod, mod.segmentation_expand_labels(ptr, dt, sh, Number(distance), spVec));
        } finally {
          spVec.delete();
        }
      })
    );
  }

  function felzenszwalb(
    image: ArrayInput,
    scale = 1,
    sigma = 0.8,
    min_size = 20,
    options?: { channel_axis?: number | null },
  ): NDArray {
    const arr = asNDArray(image);
    const channel_axis = options?.channel_axis === undefined ? -1 : options.channel_axis;
    let prepared: NDArray;
    if (arr.ndim === 2 && (channel_axis === null || channel_axis === -1)) {
      prepared = arr.reshape(arr.shape[0], arr.shape[1], 1);
    } else if (arr.ndim === 3 && channel_axis !== null) {
      const ax = channel_axis < 0 ? arr.ndim + channel_axis : channel_axis;
      prepared = ax === 2 ? arr : arr.moveaxis(ax, 2);
    } else if (arr.ndim === 2) {
      prepared = arr.reshape(arr.shape[0], arr.shape[1], 1);
    } else {
      throw new Error('felzenszwalb expects 2D or 3D image');
    }
    return withWasmInput(mod, prepared, (ptr, dt, sh) =>
      readOutputArray(mod, mod.segmentation_felzenszwalb(ptr, dt, sh, Number(scale), Number(sigma), min_size | 0)),
    );
  }

  function find_boundaries(
    label_img: ArrayInput,
    connectivity = 1,
    mode: 'thick' | 'inner' | 'outer' | 'subpixel' = 'thick',
    background = 0,
  ): NDArray {
    return withWasmInput(mod, label_img, (ptr, dt, sh) =>
      readOutputArray(mod, mod.segmentation_find_boundaries(ptr, dt, sh, connectivity | 0, mode, Number(background))),
    );
  }

  function flood(
    image: ArrayInput,
    seed_point: number | readonly number[],
    options?: {
      footprint?: ArrayInput | null;
      connectivity?: number | null;
      tolerance?: number | null;
    },
  ): NDArray {
    const seed = typeof seed_point === 'number' ? [seed_point] : [...seed_point];
    const footprint = options?.footprint ?? null;
    const conn = options?.connectivity ?? null;
    const tol = options?.tolerance ?? null;
    const hasTol = tol !== null && tol !== undefined;
    return callWasm(() =>
      withInputBuffer(mod, image, (ptr, dt, sh) =>
        withOptionalInputBuffer(mod, footprint, (fptr, fdt, fsh) => {
          const seedVec = toVecDouble(mod, seed);
          try {
            return readOutputArray(
              mod,
              mod.segmentation_flood(
                ptr, dt, sh, seedVec, fptr, fdt, fsh,
                conn === null ? -1 : (conn | 0),
                hasTol, hasTol ? Number(tol) : 0.0,
              ),
            );
          } finally {
            seedVec.delete();
          }
        })
      )
    );
  }

  function flood_fill(
    image: ArrayInput,
    seed_point: number | readonly number[],
    new_value: number | boolean,
    options?: {
      footprint?: ArrayInput | null;
      connectivity?: number | null;
      tolerance?: number | null;
      in_place?: boolean;
    },
  ): NDArray {
    const inPlace = Boolean(options?.in_place ?? false);
    const arr = image instanceof NDArray ? image : asNDArray(image);
    const mask = flood(arr, seed_point, {
      footprint: options?.footprint,
      connectivity: options?.connectivity,
      tolerance: options?.tolerance,
    });
    const target = inPlace ? arr : arr.copy();
    const maskData = mask.data as Uint8Array;
    const dst = target.data as any;
    const val = target.dtype === 'bool'
      ? (new_value ? 1 : 0)
      : (target.dtype === 'int64' || target.dtype === 'uint64')
        ? BigInt(Math.trunc(Number(new_value)))
        : Number(new_value);
    for (let i = 0; i < maskData.length; ++i) {
      if (maskData[i]) dst[i] = val;
    }
    return target;
  }

  function inverse_gaussian_gradient(image: ArrayInput, alpha = 100.0, sigma = 5.0): NDArray {
    return withWasmInput(mod, image, (ptr, dt, sh) =>
      readOutputArray(mod, mod.segmentation_inverse_gaussian_gradient(ptr, dt, sh, Number(alpha), Number(sigma))),
    );
  }

  function _resolveMorphInit(
    init_level_set: 'checkerboard' | 'disk' | ArrayInput,
    shape: readonly number[],
  ): NDArray {
    if (typeof init_level_set === 'string') {
      if (init_level_set === 'disk') return disk_level_set(shape);
      if (init_level_set === 'checkerboard') return checkerboard_level_set(shape);
      throw new Error(`Unsupported init_level_set: ${init_level_set}`);
    }
    const arr = asNDArray(init_level_set);
    const out = new Int8Array(arr.size);
    for (let i = 0; i < arr.size; ++i) out[i] = Number((arr.data as any)[i]) > 0 ? 1 : 0;
    return new NDArray(out, arr.shape, 'int8');
  }

  function morphological_chan_vese(
    image: ArrayInput,
    num_iter: number,
    init_level_set: 'checkerboard' | 'disk' | ArrayInput = 'checkerboard',
    smoothing = 1,
    lambda1 = 1,
    lambda2 = 1,
    iter_callback?: ((level_set: NDArray) => void) | null,
  ): NDArray {
    const imgArr = asNDArray(image);
    let current = _resolveMorphInit(init_level_set, imgArr.shape);
    const iters = Math.trunc(num_iter);
    const smooth = Math.trunc(smoothing);

    if (typeof iter_callback === 'function') {
      iter_callback(current);
      for (let it = 0; it < iters; ++it) {
        const rev = nextCurvaturePhase(1, smooth);
        current = callWasm(() =>
          withInputBuffer(mod, imgArr, (ptr, dt, sh) =>
            withInputBuffer(mod, current, (iptr, idt, ish) =>
              readOutputArray(
                mod,
                mod.segmentation_morphological_chan_vese(
                  ptr, dt, sh, iptr, idt, ish, 1, smooth, Number(lambda1), Number(lambda2), rev,
                ),
              )
            )
          )
        );
        iter_callback(current);
      }
      return current;
    }

    const rev = nextCurvaturePhase(iters, smooth);
    return callWasm(() =>
      withInputBuffer(mod, imgArr, (ptr, dt, sh) =>
        withInputBuffer(mod, current, (iptr, idt, ish) =>
          readOutputArray(
            mod,
            mod.segmentation_morphological_chan_vese(
              ptr, dt, sh, iptr, idt, ish, iters, smooth, Number(lambda1), Number(lambda2), rev,
            ),
          )
        )
      )
    );
  }

  function morphological_geodesic_active_contour(
    gimage: ArrayInput,
    num_iter: number,
    init_level_set: 'disk' | 'checkerboard' | ArrayInput = 'disk',
    smoothing = 1,
    threshold: 'auto' | number = 'auto',
    balloon = 0,
    iter_callback?: ((level_set: NDArray) => void) | null,
  ): NDArray {
    const imgArr = asNDArray(gimage);
    let current = _resolveMorphInit(init_level_set, imgArr.shape);
    const iters = Math.trunc(num_iter);
    const smooth = Math.trunc(smoothing);
    const autoThresh = threshold === 'auto';
    const threshVal = autoThresh ? 0.0 : Number(threshold);

    if (typeof iter_callback === 'function') {
      iter_callback(current);
      for (let it = 0; it < iters; ++it) {
        const rev = nextCurvaturePhase(1, smooth);
        current = callWasm(() =>
          withInputBuffer(mod, imgArr, (ptr, dt, sh) =>
            withInputBuffer(mod, current, (iptr, idt, ish) =>
              readOutputArray(
                mod,
                mod.segmentation_morphological_geodesic_active_contour(
                  ptr, dt, sh, iptr, idt, ish, 1, smooth, autoThresh, threshVal, Number(balloon), rev,
                ),
              )
            )
          )
        );
        iter_callback(current);
      }
      return current;
    }

    const rev = nextCurvaturePhase(iters, smooth);
    return callWasm(() =>
      withInputBuffer(mod, imgArr, (ptr, dt, sh) =>
        withInputBuffer(mod, current, (iptr, idt, ish) =>
          readOutputArray(
            mod,
            mod.segmentation_morphological_geodesic_active_contour(
              ptr, dt, sh, iptr, idt, ish, iters, smooth, autoThresh, threshVal, Number(balloon), rev,
            ),
          )
        )
      )
    );
  }

  function relabel_sequential(label_field: ArrayInput, offset = 1): [NDArray, ArrayMap, ArrayMap] {
    const res = callWasm(() =>
      withInputBuffer(mod, label_field, (ptr, dt, sh) => {
        const box = mod.segmentation_relabel_sequential(ptr, dt, sh, offset | 0);
        const relabeled = readOutputArray(mod, box.relabeled);
        const oldKeys = readOutputArray(mod, box.oldKeys);
        const newValues = readOutputArray(mod, box.newValues);
        return { relabeled, oldKeys, newValues };
      })
    );
    return [
      res.relabeled,
      new ArrayMap(res.oldKeys, res.newValues),
      new ArrayMap(res.newValues, res.oldKeys),
    ];
  }

  function join_segmentations(
    s1: ArrayInput,
    s2: ArrayInput,
    return_mapping = false,
  ): NDArray | [NDArray, ArrayMap, ArrayMap] {
    const a1 = asNDArray(s1);
    const a2 = asNDArray(s2);
    if (a1.ndim !== a2.ndim || a1.shape.some((d, i) => d !== a2.shape[i])) {
      throw new Error(`Cannot join segmentations of different shape: [${a1.shape}] vs [${a2.shape}]`);
    }
    const [s1Rel, , bmap1] = relabel_sequential(a1);
    const [s2Rel, , bmap2] = relabel_sequential(a2);
    const factor = callWasm(() =>
      withInputBuffer(mod, a2, (ptr, dt, sh) => mod.segmentation_array_max_u64(ptr, dt, sh))
    ) + 1;
    const jInitial = callWasm(() =>
      withInputBuffer(mod, s1Rel, (lptr, ldt, lsh) =>
        withInputBuffer(mod, s2Rel, (rptr, rdt, rsh) =>
          readOutputArray(mod, mod.segmentation_join_encode(lptr, ldt, lsh, rptr, rdt, rsh, factor))
        )
      )
    );
    const [j, , mapJToJInit] = relabel_sequential(jInitial);
    if (!return_mapping) return j;

    const labelsJ = mapJToJInit.out_values;
    const { q, r } = callWasm(() =>
      withInputBuffer(mod, labelsJ, (ptr, dt, sh) => {
        const box = mod.segmentation_join_divmod(ptr, dt, sh, factor);
        return {
          q: readOutputArray(mod, box.quotient),
          r: readOutputArray(mod, box.remainder),
        };
      })
    );
    const keys = mapJToJInit.in_values;
    const map1 = new ArrayMap(keys, bmap1.map(q) as NDArray);
    const map2 = new ArrayMap(keys, bmap2.map(r) as NDArray);
    return [j, map1, map2];
  }

  function mark_boundaries(
    image: ArrayInput,
    label_img: ArrayInput,
    color: readonly number[] = [1, 1, 0],
    outline_color: readonly number[] | null = null,
    mode: 'outer' | 'inner' | 'thick' | 'subpixel' = 'outer',
    background_label = 0,
  ): NDArray {
    const hasOutline = outline_color !== null && outline_color !== undefined;
    return callWasm(() =>
      withInputBuffer(mod, image, (iptr, idt, ish) =>
        withInputBuffer(mod, label_img, (lptr, ldt, lsh) => {
          const cVec = toVecDouble(mod, color);
          const ocVec = toVecDouble(mod, hasOutline ? outline_color! : []);
          try {
            return readOutputArray(
              mod,
              mod.segmentation_mark_boundaries(
                iptr, idt, ish, lptr, ldt, lsh,
                cVec, hasOutline, ocVec, mode, Number(background_label),
              ),
            );
          } finally {
            ocVec.delete();
            cVec.delete();
          }
        })
      )
    );
  }

  function quickshift(
    image: ArrayInput,
    ratio = 1.0,
    kernel_size = 5,
    max_dist = 10,
    return_tree = false,
    sigma = 0,
    convert2lab = true,
    rng = 42,
    options?: { channel_axis?: number | null },
  ): NDArray {
    if (return_tree) {
      throw new Error('quickshift return_tree=true is not supported in WASM build');
    }
    const arr = asNDArray(image);
    const channel_axis = options?.channel_axis === undefined ? -1 : options.channel_axis;
    let prepared: NDArray;
    if (arr.ndim === 2) {
      prepared = arr.reshape(arr.shape[0], arr.shape[1], 1);
    } else if (arr.ndim === 3 && channel_axis !== null) {
      const ax = channel_axis < 0 ? arr.ndim + channel_axis : channel_axis;
      prepared = ax === 2 ? arr : arr.moveaxis(ax, 2);
    } else {
      throw new Error('quickshift expects 2D or 3D image');
    }
    return callWasm(() =>
      withInputBuffer(mod, prepared, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.segmentation_quickshift(
            ptr, dt, sh, Number(ratio), Number(kernel_size), Number(max_dist),
            Number(sigma), Boolean(convert2lab), rng >>> 0,
          ),
        )
      )
    );
  }

  function random_walker(
    data: ArrayInput,
    labels: ArrayInput,
    beta = 130,
    mode = 'cg_j',
    tol = 0.001,
    _copy = true,
    return_full_prob = false,
    spacing: readonly number[] | null = null,
    options?: { prob_tol?: number; channel_axis?: number | null },
  ): NDArray {
    if (mode !== 'cg_j' && mode !== 'cg' && mode !== null) {
      throw new Error(`Unsupported random_walker mode in WASM: ${mode}`);
    }
    const arr = asNDArray(data);
    const channel_axis = options?.channel_axis ?? null;
    if (channel_axis !== null && channel_axis !== undefined) {
      throw new Error('random_walker multichannel channel_axis is not supported in WASM core');
    }
    const prob_tol = options?.prob_tol ?? 0.001;
    const sp = spacing ?? new Array<number>(arr.ndim).fill(1.0);

    return callWasm(() =>
      withInputBuffer(mod, arr, (dptr, ddt, dsh) =>
        withInputBuffer(mod, labels, (lptr, ldt, lsh) => {
          const spVec = toVecDouble(mod, sp);
          try {
            const box = mod.segmentation_random_walker(
              dptr, ddt, dsh, lptr, ldt, lsh,
              Number(beta), Number(tol), Number(prob_tol), spVec, Boolean(return_full_prob),
            );
            return readOutputArray(mod, box.output);
          } finally {
            spVec.delete();
          }
        })
      )
    );
  }

  function slic(
    image: ArrayInput,
    n_segments = 100,
    compactness = 10.0,
    max_num_iter = 10,
    sigma: number | readonly number[] = 0,
    spacing: readonly number[] | null = null,
    convert2lab: boolean | null = null,
    enforce_connectivity = true,
    min_size_factor = 0.5,
    max_size_factor = 3,
    slic_zero = false,
    start_label = 1,
    mask: ArrayInput | null = null,
    options?: { channel_axis?: number | null },
  ): NDArray {
    let arr = asNDArray(image);
    const channel_axis = options?.channel_axis === undefined ? -1 : options.channel_axis;
    const spatial_rank = arr.ndim - (channel_axis === null ? 0 : 1);
    if (spatial_rank < 1 || spatial_rank > 4) {
      throw new Error(`slic expects 1 to 4 spatial axes, got rank ${spatial_rank}`);
    }
    if (mask != null && (spatial_rank === 1 || spatial_rank === 4)) {
      throw new Error('slic does not support masks for 1D or 4D images');
    }
    if (start_label !== 0 && start_label !== 1) throw new Error('slic start_label must be 0 or 1');
    if (!Number.isInteger(n_segments) || n_segments < 1 || n_segments > 2 ** 26 ||
        !Number.isInteger(max_num_iter) || max_num_iter < 0 || max_num_iter > 0xffffffff) {
      throw new Error('slic requires valid segment and iteration counts');
    }
    const sp = spacing ?? new Array<number>(spatial_rank).fill(1);
    if (sp.length !== spatial_rank || sp.some(s => !(s >= 1 / 1024 && s <= 1024))) {
      throw new Error('slic spacing must have one finite value in [1/1024, 1024] per spatial axis');
    }
    const sig = typeof sigma === 'number' ? Array.from(sp, s => sigma / s) : sigma;
    if (sig.length !== spatial_rank || sig.some(s => !Number.isFinite(s) || s < 0)) {
      throw new Error('slic sigma must have one finite nonnegative value per spatial axis');
    }
    if (channel_axis !== null) {
      const ax = channel_axis < 0 ? arr.ndim + channel_axis : channel_axis;
      if (!Number.isInteger(ax) || ax < 0 || ax >= arr.ndim) {
        throw new Error('slic channel_axis is out of bounds');
      }
      if (ax !== arr.ndim - 1) arr = arr.moveaxis(ax, -1);
    }
    const isRgb = channel_axis !== null && arr.shape[spatial_rank] === 3;
    const lab = convert2lab ?? isRgb;
    if (lab && channel_axis !== null && !isRgb) throw new Error('slic convert2lab requires RGB channels');

    const out = callWasm(() =>
      withInputBuffer(mod, arr, (ptr, dt, sh) => {
        const sigVec = toVecDouble(mod, sig);
        const spVec = toVecDouble(mod, sp);
        try {
          return readOutputArray(
            mod,
            mod.segmentation_slic(
              ptr, dt, sh, spatial_rank, n_segments, Number(compactness),
              max_num_iter, sigVec, spVec, lab, Boolean(enforce_connectivity),
              Number(min_size_factor), Number(max_size_factor), Boolean(slic_zero), start_label,
            ),
          );
        } finally {
          spVec.delete();
          sigVec.delete();
        }
      })
    );

    if (mask !== null && mask !== undefined) {
      const mArr = asNDArray(mask);
      const outData = out.data as Int32Array;
      const mData = mArr.data as any;
      for (let i = 0; i < outData.length; ++i) {
        if (!mData[i]) outData[i] = 0;
      }
    }
    return out;
  }

  function watershed(
    image: ArrayInput,
    markers: ArrayInput | number | null = null,
    connectivity: number | ArrayInput = 1,
    offset: readonly number[] | ArrayInput | null = null,
    mask: ArrayInput | null = null,
    compactness = 0,
    watershed_line = false,
  ): NDArray {
    const markerCount = typeof markers === 'number' ? markers : -1;
    const markerArr = typeof markers === 'number' || markers === undefined ? null : markers;
    const connNum = typeof connectivity === 'number' ? connectivity : -1;
    const connArr = typeof connectivity === 'number' || connectivity === undefined ? null : connectivity;
    const hasOffset = offset !== null && offset !== undefined;
    const offsetVals = hasOffset
      ? (offset instanceof NDArray ? Array.from(offset.data as any, Number) : [...(offset as readonly number[])])
      : [];

    return callWasm(() =>
      withInputBuffer(mod, image, (iptr, idt, ish) =>
        withOptionalInputBuffer(mod, markerArr, (lptr, ldt, lsh) =>
          withOptionalInputBuffer(mod, mask, (mptr, mdt, msh) =>
            withOptionalInputBuffer(mod, connArr, (cptr, cdt, csh) => {
              const offVec = toVecDouble(mod, offsetVals);
              try {
                return readOutputArray(
                  mod,
                  mod.segmentation_watershed(
                    iptr, idt, ish, lptr, ldt, lsh, markerCount,
                    mptr, mdt, msh, connNum | 0, cptr, cdt, csh,
                    hasOffset, offVec, Number(compactness), Boolean(watershed_line),
                  ),
                );
              } finally {
                offVec.delete();
              }
            })
          )
        )
      )
    );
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

  function grabcut(
    image: ArrayInput,
    mask_or_rect: ArrayInput,
    iterCountOrOpts: number | GrabCutOptions = 5,
    modeArg: GrabCutMode = 'auto',
    options?: { bgd_model?: ArrayInput | null; fgd_model?: ArrayInput | null },
  ): [NDArray, NDArray, NDArray] {
    let iter_count = 5;
    let mode: GrabCutMode = modeArg;
    let bgd_model: ArrayInput | null = options?.bgd_model ?? null;
    let fgd_model: ArrayInput | null = options?.fgd_model ?? null;
    if (isOptionsObject(iterCountOrOpts)) {
      iter_count = iterCountOrOpts.iter_count ?? 5;
      mode = iterCountOrOpts.mode ?? modeArg;
      bgd_model = iterCountOrOpts.bgd_model ?? bgd_model;
      fgd_model = iterCountOrOpts.fgd_model ?? fgd_model;
    } else {
      iter_count = iterCountOrOpts;
    }

    const imgArr = asNDArray(image);
    const morArr = asNDArray(mask_or_rect);
    if (imgArr.ndim !== 2 && imgArr.ndim !== 3) {
      throw new Error('grabcut image must be 2D (H, W) or 3D (H, W, C)');
    }
    const h = imgArr.shape[0];
    const w = imgArr.shape[1];

    const modeLow = mode.toLowerCase();
    let resolvedMode: 'init_with_rect' | 'init_with_mask' | 'eval';
    if (modeLow === 'auto') {
      if (morArr.ndim === 1 && morArr.size === 4) {
        resolvedMode = 'init_with_rect';
      } else if (morArr.ndim === 2 && morArr.shape[0] === h && morArr.shape[1] === w) {
        resolvedMode = (bgd_model !== null && bgd_model !== undefined && fgd_model !== null && fgd_model !== undefined)
          ? 'eval'
          : 'init_with_mask';
      } else {
        throw new Error('mask_or_rect must be a 4-element rect or (H, W) mask');
      }
    } else if (modeLow === 'init_with_rect' || modeLow === 'init_with_mask' || modeLow === 'eval') {
      resolvedMode = modeLow;
    } else {
      throw new Error(`unsupported grabcut mode: '${mode}'`);
    }

    if (resolvedMode === 'init_with_rect') {
      if (morArr.ndim !== 1 || morArr.size !== 4) {
        throw new Error('rect must be a 4-element sequence (row, col, height, width)');
      }
      const rData = morArr.data as any;
      const row = Math.trunc(Number(rData[0]));
      const col = Math.trunc(Number(rData[1]));
      const rectH = Math.trunc(Number(rData[2]));
      const rectW = Math.trunc(Number(rData[3]));
      return callWasm(() =>
        withInputBuffer(mod, imgArr, (iptr, idt, ish) => {
          const box = mod.segmentation_grabcut_rect(iptr, idt, ish, row, col, rectH, rectW, iter_count | 0);
          return unpackThreeWasmArrays(box.mask, box.bgd_model, box.fgd_model);
        }),
      );
    }

    const hasModels =
      bgd_model !== null && bgd_model !== undefined &&
      fgd_model !== null && fgd_model !== undefined;
    return callWasm(() =>
      withInputBuffer(mod, imgArr, (iptr, idt, ish) =>
        withInputBuffer(mod, morArr, (mptr, mdt, msh) =>
          withOptionalInputBuffer(mod, hasModels ? bgd_model : null, (bptr, bdt, bsh) =>
            withOptionalInputBuffer(mod, hasModels ? fgd_model : null, (fptr, fdt, fsh) => {
              const box = mod.segmentation_grabcut_mask(
                iptr, idt, ish,
                mptr, mdt, msh,
                bptr, bdt, bsh,
                fptr, fdt, fsh,
                hasModels,
                resolvedMode,
                iter_count | 0,
              );
              return unpackThreeWasmArrays(box.mask, box.bgd_model, box.fgd_model);
            }),
          ),
        ),
      ),
    );
  }

  function preparePairEdge2D(
    val: number | ArrayInput,
    compactH: number,
    compactW: number,
  ): NDArray {
    if (typeof val === 'number') {
      const buf = new Float64Array(compactH * compactW);
      buf.fill(val);
      return new NDArray(buf, [compactH, compactW], 'float64');
    }
    const arr = asNDArray(val);
    if (arr.ndim === 0) {
      const buf = new Float64Array(compactH * compactW);
      buf.fill(Number((arr.data as any)[0]));
      return new NDArray(buf, [compactH, compactW], 'float64');
    }
    return arr;
  }

  function alpha_expansion(
    unary_costs: ArrayInput,
    pair_right: number | ArrayInput,
    pair_down: number | ArrayInput,
    maxItersOrOpts: number | AlphaExpansionOptions = 5,
    options?: { init_labels?: ArrayInput | null },
  ): NDArray {
    let max_iters = 5;
    let init_labels = options?.init_labels ?? null;
    if (isOptionsObject(maxItersOrOpts)) {
      max_iters = maxItersOrOpts.max_iters ?? 5;
      init_labels = maxItersOrOpts.init_labels ?? init_labels;
    } else {
      max_iters = maxItersOrOpts;
    }
    if (!Number.isInteger(max_iters) || max_iters < 0 || max_iters > 0x7fffffff) {
      throw new RangeError('alpha_expansion max_iters must be a non-negative 32-bit integer');
    }

    const uArr = asNDArray(unary_costs);
    if (uArr.ndim !== 3) {
      throw new Error('unary_costs must have shape (H, W, L)');
    }
    const [h, w, labels] = uArr.shape;
    if (Array.isArray(init_labels)) {
      // Nested JS arrays normally become float64. Check before flattening so
      // ragged rows and non-integers cannot be silently reshaped or truncated.
      if (init_labels.length !== h) throw new RangeError('init_labels must have shape (H, W)');
      const values = new Uint32Array(h * w);
      let i = 0;
      for (const row of init_labels) {
        if (!Array.isArray(row) || row.length !== w) {
          throw new RangeError('init_labels must have shape (H, W)');
        }
        for (const value of row) {
          if (!Number.isInteger(value)) throw new TypeError('init_labels must contain integers');
          if (value < 0 || value >= labels) throw new RangeError('init_labels out of range');
          values[i++] = value;
        }
      }
      init_labels = new NDArray(values, [h, w], 'uint32');
    }
    const rArr = preparePairEdge2D(pair_right, h, w > 0 ? w - 1 : 0);
    const dArr = preparePairEdge2D(pair_down, h > 0 ? h - 1 : 0, w);

    return callWasm(() =>
      withInputBuffer(mod, uArr, (uptr, udt, ush) =>
        withInputBuffer(mod, rArr, (rptr, rdt, rsh) =>
          withInputBuffer(mod, dArr, (dptr, ddt, dsh) =>
            withOptionalInputBuffer(mod, init_labels, (iptr, idt, ish) =>
              readOutputArray(
                mod,
                mod.segmentation_alpha_expansion(
                  uptr, udt, ush, rptr, rdt, rsh, dptr, ddt, dsh, max_iters, iptr, idt, ish,
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  function hierarchical_watershed(
    gradient: ArrayInput,
    markerOrWeights: ArrayInput | HierarchyMethod | null | HierarchicalWatershedOptions = null,
  ): [NDArray, NDArray, NDArray] {
    let gradInput: ArrayInput = gradient;
    let markersInput: ArrayInput | null = null;
    let method: HierarchyMethod = 'dynamics';

    let arg: ArrayInput | HierarchyMethod | null | undefined;
    if (isOptionsObject(markerOrWeights)) {
      const opts = markerOrWeights as HierarchicalWatershedOptions;
      method = opts.method ?? 'dynamics';
      arg = opts.marker_or_weights ?? null;
    } else {
      arg = markerOrWeights;
    }

    if (typeof arg === 'string') {
      method = arg;
    } else if (arg !== null && arg !== undefined) {
      const mow = asNDArray(arg);
      const isIntOrBool =
        mow.dtype === 'bool' ||
        mow.dtype === 'int8' ||
        mow.dtype === 'uint8' ||
        mow.dtype === 'int16' ||
        mow.dtype === 'uint16' ||
        mow.dtype === 'int32' ||
        mow.dtype === 'uint32' ||
        mow.dtype === 'int64' ||
        mow.dtype === 'uint64';
      if (isIntOrBool) {
        markersInput = mow;
      } else {
        gradInput = mow;
      }
    }

    const hasMarkers = markersInput !== null;
    return callWasm(() =>
      withInputBuffer(mod, gradInput, (gptr, gdt, gsh) =>
        withOptionalInputBuffer(mod, markersInput, (mptr, mdt, msh) => {
          const box = mod.segmentation_hierarchical_watershed(
            gptr, gdt, gsh, mptr, mdt, msh, hasMarkers, method,
          );
          return unpackThreeWasmArrays(box.parent, box.alt, box.labels);
        }),
      ),
    );
  }

  function ultrametric_contour_map(
    image_or_grad: ArrayInput,
    hierarchyMethodOrOpts: HierarchyMethod | UltrametricContourMapOptions = 'area',
  ): NDArray {
    const hierarchy_method = isOptionsObject(hierarchyMethodOrOpts)
      ? (hierarchyMethodOrOpts.hierarchy_method ?? 'area')
      : hierarchyMethodOrOpts;
    return withWasmInput(mod, image_or_grad, (ptr, dt, sh) =>
      readOutputArray(mod, mod.segmentation_ultrametric_contour_map(ptr, dt, sh, hierarchy_method)),
    );
  }

  function snic(
    image: ArrayInput,
    nSegmentsOrOpts: number | SnicOptions = 100,
    compactnessArg = 10.0,
    options?: Omit<SnicOptions, 'n_segments' | 'compactness'>,
  ): NDArray {
    let n_segments = 100;
    let compactness = compactnessArg;
    let spacing = options?.spacing ?? null;
    let convert2lab = options?.convert2lab ?? null;
    let mask = options?.mask ?? null;
    let start_label = options?.start_label ?? 1;

    if (isOptionsObject(nSegmentsOrOpts)) {
      n_segments = nSegmentsOrOpts.n_segments ?? 100;
      compactness = nSegmentsOrOpts.compactness ?? compactnessArg;
      spacing = nSegmentsOrOpts.spacing ?? spacing;
      convert2lab = nSegmentsOrOpts.convert2lab ?? convert2lab;
      mask = nSegmentsOrOpts.mask ?? mask;
      start_label = nSegmentsOrOpts.start_label ?? start_label;
    } else {
      n_segments = nSegmentsOrOpts;
    }

    const arr = asNDArray(image);
    const hasMask = mask !== null && mask !== undefined;
    const maskArr = hasMask ? asNDArray(mask!) : null;
    const convert2labMode = convert2lab === null || convert2lab === undefined ? -1 : (convert2lab ? 1 : 0);

    let spVals: number[];
    if (spacing === null || spacing === undefined) {
      spVals = [];
    } else if (typeof spacing === 'number') {
      let rank = 2;
      if (arr.ndim === 4) {
        rank = 3;
      } else if (arr.ndim === 3) {
        if (convert2labMode === 1) rank = 2;
        else if (maskArr && maskArr.ndim === 3) rank = 3;
        else if (maskArr && maskArr.ndim === 2) rank = 2;
        else if (arr.shape[2] <= 4) rank = 2;
        else rank = 3;
      }
      spVals = new Array<number>(rank).fill(spacing);
    } else {
      spVals = [...spacing];
    }

    return callWasm(() =>
      withInputBuffer(mod, arr, (iptr, idt, ish) =>
        withOptionalInputBuffer(mod, maskArr, (mptr, mdt, msh) => {
          const spVec = toVecDouble(mod, spVals);
          try {
            return readOutputArray(
              mod,
              mod.segmentation_snic(
                iptr, idt, ish,
                n_segments | 0,
                Number(compactness),
                spVec,
                convert2labMode,
                mptr, mdt, msh,
                hasMask,
                start_label | 0,
              ),
            );
          } finally {
            spVec.delete();
          }
        }),
      ),
    );
  }

  function level_set_narrow_band(
    image: ArrayInput,
    init_phi: ArrayInput | LevelSetNarrowBandOptions | null = null,
    options: LevelSetNarrowBandOptions = {},
  ): [NDArray, NDArray] {
    let phiInput: ArrayInput | null = null;
    let opts: LevelSetNarrowBandOptions = options;
    if (isOptionsObject(init_phi)) {
      opts = init_phi as LevelSetNarrowBandOptions;
    } else {
      phiInput = (init_phi ?? null) as ArrayInput | null;
    }
    const {
      method = 'chan_vese',
      max_iters = 200,
      mu = 0.2,
      lambda1 = 1.0,
      lambda2 = 1.0,
      dt = 0.5,
      reinit_interval = 10,
      tol = 1e-3,
    } = opts;

    return callWasm(() =>
      withInputBuffer(mod, image, (iptr, idt, ish) =>
        withOptionalInputBuffer(mod, phiInput, (pptr, pdt, psh, pArr) => {
          const box = mod.segmentation_level_set_narrow_band(
            iptr, idt, ish,
            pArr !== null, pptr, pdt, psh,
            method, Math.trunc(max_iters), Number(mu), Number(lambda1), Number(lambda2),
            Number(dt), Math.trunc(reinit_interval), Number(tol),
          );
          let mask: NDArray;
          try {
            mask = readOutputArray(mod, box.mask);
          } catch (err) {
            try { box.phi?.delete?.(); } catch {}
            throw err;
          }
          const phi = readOutputArray(mod, box.phi);
          return [mask, phi] as [NDArray, NDArray];
        }),
      ),
    );
  }

  return {
    ArrayMap,
    active_contour,
    alpha_expansion,
    chan_vese,
    checkerboard_level_set,
    clear_border,
    disk_level_set,
    expand_labels,
    felzenszwalb,
    find_boundaries,
    flood,
    flood_fill,
    grabcut,
    hierarchical_watershed,
    inverse_gaussian_gradient,
    join_segmentations,
    level_set_narrow_band,
    mark_boundaries,
    morphological_chan_vese,
    morphological_geodesic_active_contour,
    quickshift,
    random_walker,
    relabel_sequential,
    slic,
    snic,
    ultrametric_contour_map,
    watershed,
  };
}
