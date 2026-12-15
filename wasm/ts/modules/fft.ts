import {
  HeapNDArray,
  NDArray,
  asNDArray,
  dtypeToCode,
  readOutputArray,
  readOutputArrayList,
  toVecDouble,
  toVecInt,
  toVecString,
  translateWasmError,
  withWasmInput,
} from '../ndarray.js';
import { isOptionsObject } from '../helpers.js';
import { AnyTypedArray, DTypeName, SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export type DwtResult = [NDArray, NDArray] | [NDArray, [NDArray, NDArray, NDArray]] | Record<string, NDArray>;
export type SwtLevelResult = [NDArray, NDArray] | [NDArray, [NDArray, NDArray, NDArray]];
export type WavedecDetail = NDArray | [NDArray, NDArray, NDArray] | Record<string, NDArray>;
export type WavedecResult = [NDArray, ...WavedecDetail[]];

export interface DwtOptions {
  wavelet?: string;
  mode?: string;
  axes?: number[] | number | null;
}

export interface IdwtOptions {
  wavelet?: string;
  mode?: string;
  axes?: number[] | number | null;
}

export interface WavedecOptions {
  wavelet?: string;
  level?: number | null;
  mode?: string;
  axes?: number[] | number | null;
}

export interface WaverecOptions {
  wavelet?: string;
  mode?: string;
  axes?: number[] | number | null;
}

export interface SwtOptions {
  wavelet?: string;
  level?: number;
  start_level?: number;
  axes?: number[] | number | null;
}

function resolveAxes(mod: SlimCVWasmModule, axes?: number[] | number | null) {
  if (axes === undefined || axes === null) return toVecInt(mod, []);
  if (typeof axes === 'number') return toVecInt(mod, [axes]);
  return toVecInt(mod, axes);
}

function normalizeAxesList(axes: number[] | number | null | undefined, ndim: number): number[] {
  if (axes === undefined || axes === null) {
    return Array.from({ length: ndim }, (_, i) => i);
  }
  const raw = typeof axes === 'number' ? [axes] : axes;
  if (raw.length === 0) {
    throw new Error('axes must be nonempty');
  }
  const seen = new Array<boolean>(ndim).fill(false);
  const out: number[] = [];
  for (const item of raw) {
    let ax = Math.trunc(item);
    if (ax < 0) ax += ndim;
    if (ax < 0 || ax >= ndim) {
      throw new RangeError(`axis ${item} out of bounds for array of dimension ${ndim}`);
    }
    if (seen[ax]) {
      throw new Error('axes must be unique');
    }
    seen[ax] = true;
    out.push(ax);
  }
  return out;
}

function unpackWaveletBands(
  mod: SlimCVWasmModule,
  bandsBox: any,
): Array<{ key: string; array: NDArray }> {
  const keysVec = bandsBox.keys;
  let arrays: NDArray[];
  try {
    arrays = readOutputArrayList(mod, bandsBox.arrays);
  } catch (err) {
    keysVec.delete();
    throw err;
  }
  const keys: string[] = [];
  try {
    const n = keysVec.size();
    for (let i = 0; i < n; ++i) {
      keys.push(keysVec.get(i));
    }
  } finally {
    keysVec.delete();
  }
  if (keys.length !== arrays.length) {
    throw new Error('Mismatched wavelet band metadata lengths');
  }
  return keys.map((key, i) => ({ key, array: arrays[i] }));
}

function formatSubbands(items: Array<{ key: string; array: NDArray }>, numAxes: number): DwtResult {
  const byKey = new Map<string, NDArray>();
  for (const it of items) byKey.set(it.key, it.array);
  if (numAxes === 1) {
    return [byKey.get('a')!, byKey.get('d')!];
  }
  if (numAxes === 2) {
    // PyWavelets dwt2 order: [cA, [cH, cV, cD]] = [aa, [da, ad, dd]]
    return [byKey.get('aa')!, [byKey.get('da')!, byKey.get('ad')!, byKey.get('dd')!]];
  }
  const out: Record<string, NDArray> = {};
  for (const it of items) {
    out[it.key] = it.array;
  }
  return out;
}

function is2DDetailTuple(item: unknown, expectedNumAxes: number | null): item is [any, any, any] {
  if (!Array.isArray(item) || item.length !== 3) return false;
  if (expectedNumAxes === 2) {
    return item.some(
      (el) =>
        el === null ||
        el === undefined ||
        el instanceof NDArray ||
        ArrayBuffer.isView(el) ||
        Array.isArray(el),
    );
  }
  return item.some(
    (el) =>
      el === null ||
      el === undefined ||
      el instanceof NDArray ||
      ArrayBuffer.isView(el) ||
      (Array.isArray(el) && el.length > 0 && Array.isArray(el[0])),
  );
}

interface RawSubbandEntry {
  key: string;
  val: ArrayInput | null | undefined;
}

function chooseMaterializeDtype(present: NDArray[]): DTypeName {
  let allI16 = true;
  let allI32Compat = true;
  let allF32 = true;
  for (const arr of present) {
    if (arr.dtype === 'complex64' || arr.dtype === 'complex128') {
      throw new TypeError('wavelets expect real arrays');
    }
    if (arr.dtype !== 'int16') allI16 = false;
    if (arr.dtype !== 'int16' && arr.dtype !== 'int32') allI32Compat = false;
    if (arr.dtype !== 'float32') allF32 = false;
  }
  if (allI16) return 'int16';
  if (allI32Compat) return 'int32';
  if (allF32) return 'float32';
  return 'float64';
}

function materializeSubbands(
  entries: RawSubbandEntry[],
  resolvedAxes: number[],
  fallbackShape?: readonly number[],
  overrideDtype?: DTypeName,
): Array<{ key: string; array: NDArray }> {
  const parsed: Array<NDArray | null> = entries.map((e) =>
    e.val === null || e.val === undefined ? null : asNDArray(e.val),
  );
  const present = parsed.filter((x): x is NDArray => x !== null);
  const refShape = present.length > 0 ? present[0].shape : fallbackShape;
  if (!refShape) {
    throw new Error('idwt requires at least one non-null subband');
  }

  const fillDtype = overrideDtype ?? chooseMaterializeDtype(present);
  const dimA = [...refShape];
  const dimD = [...refShape];
  const hasA = new Array<boolean>(refShape.length).fill(false);
  const hasD = new Array<boolean>(refShape.length).fill(false);

  for (let idx = 0; idx < entries.length; ++idx) {
    const arr = parsed[idx];
    if (!arr) continue;
    const key = entries[idx].key;
    if (key.length !== resolvedAxes.length) {
      throw new Error('wavelet subband key length does not match axes length');
    }
    for (let i = 0; i < resolvedAxes.length; ++i) {
      const ax = resolvedAxes[i];
      if (key[i] === 'a') {
        dimA[ax] = arr.shape[ax];
        hasA[ax] = true;
      } else {
        dimD[ax] = arr.shape[ax];
        hasD[ax] = true;
      }
    }
  }

  return entries.map((e, idx) => {
    const existing = parsed[idx];
    if (existing !== null) {
      return { key: e.key, array: existing };
    }
    const shape = [...refShape];
    for (let i = 0; i < resolvedAxes.length; ++i) {
      const ax = resolvedAxes[i];
      if (e.key[i] === 'a') {
        shape[ax] = hasA[ax] ? dimA[ax] : dimD[ax];
      } else {
        shape[ax] = hasD[ax] ? dimD[ax] : dimA[ax];
      }
    }
    return { key: e.key, array: NDArray.zeros([...shape], fillDtype) };
  });
}

export function createFftModule(mod: SlimCVWasmModule) {
  function fftn(x: ArrayInput, axes: number[] | number | null = null, norm = 'backward'): NDArray {
    const axVec = resolveAxes(mod, axes);
    try {
      return withWasmInput(mod, x, (ptr, dt, sh) =>
        readOutputArray(mod, mod.fft_c2c_nd(ptr, dt, sh, axVec, norm, true)),
      );
    } finally {
      axVec.delete();
    }
  }

  function ifftn(x: ArrayInput, axes: number[] | number | null = null, norm = 'backward'): NDArray {
    const axVec = resolveAxes(mod, axes);
    try {
      return withWasmInput(mod, x, (ptr, dt, sh) =>
        readOutputArray(mod, mod.fft_c2c_nd(ptr, dt, sh, axVec, norm, false)),
      );
    } finally {
      axVec.delete();
    }
  }

  function rfftn(x: ArrayInput, axes: number[] | number | null = null, norm = 'backward'): NDArray {
    const axVec = resolveAxes(mod, axes);
    try {
      return withWasmInput(mod, x, (ptr, dt, sh) =>
        readOutputArray(mod, mod.fft_rfftn(ptr, dt, sh, axVec, norm)),
      );
    } finally {
      axVec.delete();
    }
  }

  function irfftn(
    x: ArrayInput,
    s: number[] | null = null,
    axes: number[] | number | null = null,
    norm = 'backward',
  ): NDArray {
    // Empty vectors represent omitted arguments on the native side.
    const axisList = typeof axes === 'number' ? [axes] : axes;
    if ((s !== null && !s.length) || (axisList !== null && !axisList.length)) {
      throw new RangeError('s and axes must be nonempty');
    }
    if (axisList?.some(axis => axis !== (axis | 0))) {
      throw new RangeError('axes must contain integers within range');
    }
    const sVec = toVecDouble(mod, s ?? []);
    const axVec = resolveAxes(mod, axisList);
    try {
      return withWasmInput(mod, x, (ptr, dt, sh) =>
        readOutputArray(mod, mod.fft_irfftn(ptr, dt, sh, sVec, axVec, norm)),
      );
    } finally {
      sVec.delete();
      axVec.delete();
    }
  }

  function dctn(x: ArrayInput, type = 2, axes: number[] | number | null = null, norm = 'backward'): NDArray {
    const axVec = resolveAxes(mod, axes);
    try {
      return withWasmInput(mod, x, (ptr, dt, sh) =>
        readOutputArray(mod, mod.fft_dcst(ptr, dt, sh, type, axVec, norm, true, false)),
      );
    } finally {
      axVec.delete();
    }
  }

  function idctn(x: ArrayInput, type = 2, axes: number[] | number | null = null, norm = 'backward'): NDArray {
    const axVec = resolveAxes(mod, axes);
    try {
      return withWasmInput(mod, x, (ptr, dt, sh) =>
        readOutputArray(mod, mod.fft_dcst(ptr, dt, sh, type, axVec, norm, true, true)),
      );
    } finally {
      axVec.delete();
    }
  }

  function dstn(x: ArrayInput, type = 2, axes: number[] | number | null = null, norm = 'backward'): NDArray {
    const axVec = resolveAxes(mod, axes);
    try {
      return withWasmInput(mod, x, (ptr, dt, sh) =>
        readOutputArray(mod, mod.fft_dcst(ptr, dt, sh, type, axVec, norm, false, false)),
      );
    } finally {
      axVec.delete();
    }
  }

  function idstn(x: ArrayInput, type = 2, axes: number[] | number | null = null, norm = 'backward'): NDArray {
    const axVec = resolveAxes(mod, axes);
    try {
      return withWasmInput(mod, x, (ptr, dt, sh) =>
        readOutputArray(mod, mod.fft_dcst(ptr, dt, sh, type, axVec, norm, false, true)),
      );
    } finally {
      axVec.delete();
    }
  }

  function next_fast_len(target: number, real = false): number {
    return mod.fft_next_fast_len(target, real);
  }

  function callPackedBandInverse(
    packed: Array<{ key: string; array: NDArray }>,
    wavelet: string,
    mode: string,
    axes: number[] | number | null,
    isWaverec: boolean,
  ): NDArray {
    const keys: string[] = [];
    const ptrs: number[] = [];
    const dtypeCodes: number[] = [];
    const flatShapes: number[] = [];
    const shapeLens: number[] = [];
    const heapArrays: HeapNDArray[] = [];

    try {
      for (const band of packed) {
        const heap = HeapNDArray.from(mod, band.array);
        heapArrays.push(heap);
        keys.push(band.key);
        ptrs.push(heap.ptr);
        dtypeCodes.push(dtypeToCode(heap.dtype));
        shapeLens.push(heap.shape.length);
        for (const dim of heap.shape) {
          flatShapes.push(dim);
        }
      }

      const keysVec = toVecString(mod, keys);
      const ptrsVec = toVecDouble(mod, ptrs);
      const dtVec = toVecInt(mod, dtypeCodes);
      const flatShapesVec = toVecDouble(mod, flatShapes);
      const shapeLensVec = toVecInt(mod, shapeLens);
      const axVec = resolveAxes(mod, axes);
      try {
        const wasmArr = isWaverec
          ? mod.fft_waverec(keysVec, ptrsVec, dtVec, flatShapesVec, shapeLensVec, wavelet, mode, axVec)
          : mod.fft_idwt(keysVec, ptrsVec, dtVec, flatShapesVec, shapeLensVec, wavelet, mode, axVec);
        return readOutputArray(mod, wasmArr);
      } finally {
        axVec.delete();
        shapeLensVec.delete();
        flatShapesVec.delete();
        dtVec.delete();
        ptrsVec.delete();
        keysVec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      for (const heap of heapArrays) {
        heap.dispose();
      }
    }
  }

  function dwt(
    x: ArrayInput,
    waveletOrOpts: string | DwtOptions = 'haar',
    modeArg = 'symmetric',
    axesArg: number[] | number | null = null,
  ): DwtResult {
    let wavelet = 'haar';
    let mode = modeArg;
    let axes = axesArg;
    if (isOptionsObject(waveletOrOpts)) {
      wavelet = waveletOrOpts.wavelet ?? 'haar';
      mode = waveletOrOpts.mode ?? modeArg;
      axes = waveletOrOpts.axes ?? axesArg;
    } else {
      wavelet = waveletOrOpts;
    }

    const arr = asNDArray(x);
    const resolvedAxes = normalizeAxesList(axes, arr.ndim);
    const axVec = resolveAxes(mod, resolvedAxes);
    try {
      const items = withWasmInput(mod, arr, (ptr, dt, sh) =>
        unpackWaveletBands(mod, mod.fft_dwt(ptr, dt, sh, wavelet, mode, axVec)),
      );
      return formatSubbands(items, resolvedAxes.length);
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      axVec.delete();
    }
  }

  function idwt(
    coeffs:
      | [ArrayInput | null | undefined, ArrayInput | null | undefined]
      | [ArrayInput | null | undefined, [ArrayInput | null | undefined, ArrayInput | null | undefined, ArrayInput | null | undefined] | null | undefined]
      | Record<string, ArrayInput | null | undefined>,
    waveletOrOpts: string | IdwtOptions = 'haar',
    modeArg = 'symmetric',
    axesArg: number[] | number | null = null,
  ): NDArray {
    let wavelet = 'haar';
    let mode = modeArg;
    let axes = axesArg;
    if (isOptionsObject(waveletOrOpts)) {
      wavelet = waveletOrOpts.wavelet ?? 'haar';
      mode = waveletOrOpts.mode ?? modeArg;
      axes = waveletOrOpts.axes ?? axesArg;
    } else {
      wavelet = waveletOrOpts;
    }

    const entries: RawSubbandEntry[] = [];
    if (Array.isArray(coeffs)) {
      if (coeffs.length !== 2) {
        throw new Error('coeffs tuple must have length 2: [cA, cD] or [cA, [cH, cV, cD]]');
      }
      const expectedAxes = axes === null || axes === undefined
        ? null
        : (typeof axes === 'number' ? 1 : axes.length);
      if (is2DDetailTuple(coeffs[1], expectedAxes)) {
        entries.push({ key: 'aa', val: coeffs[0] });
        entries.push({ key: 'da', val: coeffs[1][0] });
        entries.push({ key: 'ad', val: coeffs[1][1] });
        entries.push({ key: 'dd', val: coeffs[1][2] });
      } else if (coeffs[1] === null || coeffs[1] === undefined) {
        if (expectedAxes === 2) {
          entries.push({ key: 'aa', val: coeffs[0] });
          entries.push({ key: 'da', val: null });
          entries.push({ key: 'ad', val: null });
          entries.push({ key: 'dd', val: null });
        } else {
          entries.push({ key: 'a', val: coeffs[0] });
          entries.push({ key: 'd', val: null });
        }
      } else {
        entries.push({ key: 'a', val: coeffs[0] });
        entries.push({ key: 'd', val: coeffs[1] as ArrayInput });
      }
    } else if (isOptionsObject(coeffs)) {
      for (const [key, val] of Object.entries(coeffs)) {
        entries.push({ key, val });
      }
    } else {
      throw new TypeError('coeffs must be a tuple or record of subbands');
    }

    const firstPresent = entries.find((e) => e.val !== null && e.val !== undefined);
    if (!firstPresent) {
      throw new Error('idwt requires at least one non-null subband');
    }
    const refArr = asNDArray(firstPresent.val!);
    const resolvedAxes = normalizeAxesList(axes, refArr.ndim);
    const materialized = materializeSubbands(entries, resolvedAxes);
    return callPackedBandInverse(materialized, wavelet, mode, resolvedAxes, false);
  }

  function wavedec(
    x: ArrayInput,
    waveletOrOpts: string | WavedecOptions = 'haar',
    levelArg: number | null = null,
    modeArg = 'symmetric',
    axesArg: number[] | number | null = null,
  ): WavedecResult {
    let wavelet = 'haar';
    let level = levelArg;
    let mode = modeArg;
    let axes = axesArg;
    if (isOptionsObject(waveletOrOpts)) {
      wavelet = waveletOrOpts.wavelet ?? 'haar';
      level = waveletOrOpts.level ?? levelArg;
      mode = waveletOrOpts.mode ?? modeArg;
      axes = waveletOrOpts.axes ?? axesArg;
    } else {
      wavelet = waveletOrOpts;
    }
    if (level !== null && level !== undefined && (!Number.isInteger(level) || level < 0)) {
      throw new Error('wavedec level must be >= 0');
    }

    const arr = asNDArray(x);
    const resolvedAxes = normalizeAxesList(axes, arr.ndim);
    const axVec = resolveAxes(mod, resolvedAxes);
    const levelInt = level === null || level === undefined ? -1 : (level | 0);
    try {
      const items = withWasmInput(mod, arr, (ptr, dt, sh) =>
        unpackWaveletBands(mod, mod.fft_wavedec(ptr, dt, sh, wavelet, levelInt, mode, axVec)),
      );
      if (items.length === 0) {
        throw new Error('wavedec returned no coefficients');
      }
      const out: WavedecResult = [items[0].array];
      const byLevel = new Map<number, Array<{ key: string; array: NDArray }>>();
      let maxLevel = -1;
      for (let i = 1; i < items.length; ++i) {
        const colon = items[i].key.indexOf(':');
        if (colon < 0) {
          throw new Error(`Invalid wavedec detail key: ${items[i].key}`);
        }
        const lv = Number.parseInt(items[i].key.slice(0, colon), 10);
        const subKey = items[i].key.slice(colon + 1);
        if (lv > maxLevel) maxLevel = lv;
        let list = byLevel.get(lv);
        if (!list) {
          list = [];
          byLevel.set(lv, list);
        }
        list.push({ key: subKey, array: items[i].array });
      }
      const numAxes = resolvedAxes.length;
      for (let lv = 0; lv <= maxLevel; ++lv) {
        const lvItems = byLevel.get(lv) ?? [];
        const lvMap = new Map<string, NDArray>(lvItems.map((it) => [it.key, it.array]));
        if (numAxes === 1) {
          out.push(lvMap.get('d')!);
        } else if (numAxes === 2) {
          out.push([lvMap.get('da')!, lvMap.get('ad')!, lvMap.get('dd')!]);
        } else {
          const rec: Record<string, NDArray> = {};
          for (const it of lvItems) rec[it.key] = it.array;
          out.push(rec);
        }
      }
      return out;
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      axVec.delete();
    }
  }

  function waverec(
    coeffs: readonly any[],
    waveletOrOpts: string | WaverecOptions = 'haar',
    modeArg = 'symmetric',
    axesArg: number[] | number | null = null,
  ): NDArray {
    let wavelet = 'haar';
    let mode = modeArg;
    let axes = axesArg;
    if (isOptionsObject(waveletOrOpts)) {
      wavelet = waveletOrOpts.wavelet ?? 'haar';
      mode = waveletOrOpts.mode ?? modeArg;
      axes = waveletOrOpts.axes ?? axesArg;
    } else {
      wavelet = waveletOrOpts;
    }
    if (!Array.isArray(coeffs) || coeffs.length === 0) {
      throw new Error('waverec coeffs must be a non-empty array [cAn, ...]');
    }
    const approxArr = asNDArray(coeffs[0]);
    const resolvedAxes = normalizeAxesList(axes, approxArr.ndim);
    const numAxes = resolvedAxes.length;
    const approxKey = 'a'.repeat(numAxes);

    const packed: Array<{ key: string; array: NDArray }> = [
      { key: approxKey, array: approxArr },
    ];

    const detailDtype: DTypeName = approxArr.dtype === 'float32' ? 'float32' : 'float64';
    let prevShape = [...approxArr.shape];
    for (let lv = 1; lv < coeffs.length; ++lv) {
      const item = coeffs[lv];
      const lvEntries: RawSubbandEntry[] = [];
      if (numAxes === 1) {
        lvEntries.push({ key: 'd', val: item });
      } else if (isOptionsObject(item)) {
        for (const [k, v] of Object.entries(item)) {
          lvEntries.push({ key: k, val: v as ArrayInput | null | undefined });
        }
      } else if (numAxes === 2 && Array.isArray(item) && item.length === 3) {
        lvEntries.push({ key: 'da', val: item[0] });
        lvEntries.push({ key: 'ad', val: item[1] });
        lvEntries.push({ key: 'dd', val: item[2] });
      } else if (numAxes === 2 && (item === null || item === undefined)) {
        lvEntries.push({ key: 'da', val: null });
        lvEntries.push({ key: 'ad', val: null });
        lvEntries.push({ key: 'dd', val: null });
      } else {
        throw new Error('waverec ND detail coeffs must be records (or [cH, cV, cD] for 2D)');
      }
      const materialized = materializeSubbands(lvEntries, resolvedAxes, prevShape, detailDtype);
      const lvIdx = lv - 1;
      for (const sb of materialized) {
        packed.push({ key: `${lvIdx}:${sb.key}`, array: sb.array });
      }
      prevShape = [...materialized[0].array.shape];
    }

    return callPackedBandInverse(packed, wavelet, mode, resolvedAxes, true);
  }

  function swt(
    x: ArrayInput,
    waveletOrOpts: string | SwtOptions = 'haar',
    levelArg = 1,
    startLevelArg = 0,
    axesArg: number[] | number | null = null,
  ): SwtLevelResult[] {
    let wavelet = 'haar';
    let level = levelArg;
    let start_level = startLevelArg;
    let axes = axesArg;
    if (isOptionsObject(waveletOrOpts)) {
      wavelet = waveletOrOpts.wavelet ?? 'haar';
      level = waveletOrOpts.level ?? levelArg;
      start_level = waveletOrOpts.start_level ?? startLevelArg;
      axes = waveletOrOpts.axes ?? axesArg;
    } else {
      wavelet = waveletOrOpts;
    }
    if (!Number.isInteger(level) || level < 1) {
      throw new Error('swt level must be >= 1');
    }
    if (!Number.isInteger(start_level) || start_level < 0) {
      throw new Error('swt start_level must be >= 0');
    }

    const arr = asNDArray(x);
    const resolvedAxes = normalizeAxesList(axes, arr.ndim);
    if (resolvedAxes.length > 2) {
      throw new Error('swt supports 1D and 2D transforms');
    }
    const axVec = resolveAxes(mod, resolvedAxes);
    try {
      const items = withWasmInput(mod, arr, (ptr, dt, sh) =>
        unpackWaveletBands(mod, mod.fft_swt(ptr, dt, sh, wavelet, level | 0, start_level | 0, axVec)),
      );
      const byLevel = new Map<number, Array<{ key: string; array: NDArray }>>();
      for (const it of items) {
        const colon = it.key.indexOf(':');
        if (colon < 0) {
          throw new Error(`Invalid swt key: ${it.key}`);
        }
        const lv = Number.parseInt(it.key.slice(0, colon), 10);
        const subKey = it.key.slice(colon + 1);
        let list = byLevel.get(lv);
        if (!list) {
          list = [];
          byLevel.set(lv, list);
        }
        list.push({ key: subKey, array: it.array });
      }
      const out: SwtLevelResult[] = [];
      for (let lv = 0; lv < level; ++lv) {
        const lvItems = byLevel.get(lv) ?? [];
        out.push(formatSubbands(lvItems, resolvedAxes.length) as [NDArray, NDArray] | [NDArray, [NDArray, NDArray, NDArray]]);
      }
      return out;
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      axVec.delete();
    }
  }

  return {
    fftn,
    ifftn,
    rfftn,
    irfftn,
    dctn,
    idctn,
    dstn,
    idstn,
    next_fast_len,
    dwt,
    idwt,
    wavedec,
    waverec,
    swt,
  };
}
