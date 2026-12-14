import { type AnyTypedArray, type DTypeName, type SlimCVWasmModule, WasmDType } from './types.js';

export function dtypeToCode(dt: DTypeName): WasmDType {
  switch (dt) {
    case 'bool': return WasmDType.Bool;
    case 'uint8': return WasmDType.UInt8;
    case 'int8': return WasmDType.Int8;
    case 'uint16': return WasmDType.UInt16;
    case 'int16': return WasmDType.Int16;
    case 'uint32': return WasmDType.UInt32;
    case 'int32': return WasmDType.Int32;
    case 'uint64': return WasmDType.UInt64;
    case 'int64': return WasmDType.Int64;
    case 'float32': return WasmDType.Float32;
    case 'float64': return WasmDType.Float64;
    case 'complex64': return WasmDType.Complex64;
    case 'complex128': return WasmDType.Complex128;
  }
}

export function codeToDType(code: number): DTypeName {
  switch (code) {
    case WasmDType.Bool: return 'bool';
    case WasmDType.UInt8: return 'uint8';
    case WasmDType.Int8: return 'int8';
    case WasmDType.UInt16: return 'uint16';
    case WasmDType.Int16: return 'int16';
    case WasmDType.UInt32: return 'uint32';
    case WasmDType.Int32: return 'int32';
    case WasmDType.UInt64: return 'uint64';
    case WasmDType.Int64: return 'int64';
    case WasmDType.Float32: return 'float32';
    case WasmDType.Float64: return 'float64';
    case WasmDType.Complex64: return 'complex64';
    case WasmDType.Complex128: return 'complex128';
    default: throw new Error(`Unsupported WasmDType code: ${code}`);
  }
}

export function dtypeItemSize(dt: DTypeName): number {
  switch (dt) {
    case 'bool':
    case 'uint8':
    case 'int8': return 1;
    case 'uint16':
    case 'int16': return 2;
    case 'uint32':
    case 'int32':
    case 'float32': return 4;
    case 'uint64':
    case 'int64':
    case 'float64':
    case 'complex64': return 8;
    case 'complex128': return 16;
  }
}

export function allocTypedArray(dt: DTypeName, numel: number): AnyTypedArray {
  switch (dt) {
    case 'bool':
    case 'uint8': return new Uint8Array(numel);
    case 'int8': return new Int8Array(numel);
    case 'uint16': return new Uint16Array(numel);
    case 'int16': return new Int16Array(numel);
    case 'uint32': return new Uint32Array(numel);
    case 'int32': return new Int32Array(numel);
    case 'uint64': return new BigUint64Array(numel);
    case 'int64': return new BigInt64Array(numel);
    case 'float32': return new Float32Array(numel);
    case 'complex64': return new Float32Array(numel * 2);
    case 'float64': return new Float64Array(numel);
    case 'complex128': return new Float64Array(numel * 2);
  }
}

export function inferDType(arr: ArrayLike<any> | AnyTypedArray): DTypeName {
  if (arr instanceof Uint8Array) return 'uint8';
  if (arr instanceof Uint8ClampedArray) return 'uint8';
  if (arr instanceof Int8Array) return 'int8';
  if (arr instanceof Uint16Array) return 'uint16';
  if (arr instanceof Int16Array) return 'int16';
  if (arr instanceof Uint32Array) return 'uint32';
  if (arr instanceof Int32Array) return 'int32';
  if (typeof BigUint64Array !== 'undefined' && arr instanceof BigUint64Array) return 'uint64';
  if (typeof BigInt64Array !== 'undefined' && arr instanceof BigInt64Array) return 'int64';
  if (arr instanceof Float32Array) return 'float32';
  if (arr instanceof Float64Array) return 'float64';
  return 'float64';
}

export function computeStrides(shape: readonly number[]): number[] {
  const strides = new Array<number>(shape.length);
  let stride = 1;
  for (let i = shape.length - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= shape[i];
  }
  return strides;
}

// Internal identity check for the pipeline. Private fields reject proxies without
// invoking traps, including replacements for the mutable layout arrays.
export let hasOriginalArrayLayout: (value: unknown) => value is NDArray;

export class NDArray {
  readonly data: AnyTypedArray;
  readonly shape: number[];
  readonly dtype: DTypeName;
  readonly strides: number[];
  readonly #shape: number[];
  readonly #strides: number[];

  static {
    hasOriginalArrayLayout = (value): value is NDArray =>
      typeof value === 'object' && value !== null && #shape in value &&
      Object.getPrototypeOf(value) === NDArray.prototype &&
      Object.getOwnPropertyDescriptor(value, 'shape')?.value === value.#shape &&
      Object.getOwnPropertyDescriptor(value, 'strides')?.value === value.#strides;
  }

  constructor(data: AnyTypedArray, shape: number[], dtype: DTypeName) {
    const expected = shape.reduce((a, b) => a * b, 1);
    const mult = dtype === 'complex64' || dtype === 'complex128' ? 2 : 1;
    if (data.length !== expected * mult) {
      throw new Error(`NDArray buffer length ${data.length} does not match shape [${shape.join(', ')}] for dtype ${dtype}`);
    }
    this.data = data;
    this.shape = this.#shape = [...shape];
    this.dtype = dtype;
    this.strides = this.#strides = computeStrides(this.shape);
  }

  get ndim(): number {
    return this.shape.length;
  }

  get size(): number {
    return this.shape.reduce((a, b) => a * b, 1);
  }

  copy(): NDArray {
    const out = allocTypedArray(this.dtype, this.size);
    (out as any).set(this.data as any);
    return new NDArray(out, [...this.shape], this.dtype);
  }

  reshape(...newShape: number[]): NDArray {
    const flat = newShape.length === 1 && Array.isArray(newShape[0]) ? (newShape[0] as unknown as number[]) : newShape;
    let inferIdx = -1;
    let knownProd = 1;
    const resolved = flat.map((d, idx) => {
      if (d === -1) {
        if (inferIdx !== -1) throw new Error('Can only specify one unknown dimension');
        inferIdx = idx;
        return 1;
      }
      knownProd *= d;
      return d;
    });
    if (inferIdx !== -1) {
      if (knownProd === 0 || this.size % knownProd !== 0) {
        throw new Error(`Cannot reshape array of size ${this.size}`);
      }
      resolved[inferIdx] = this.size / knownProd;
    }
    if (resolved.reduce((a, b) => a * b, 1) !== this.size) {
      throw new Error(`Cannot reshape array of size ${this.size} into shape [${resolved.join(', ')}]`);
    }
    return new NDArray(this.data, resolved, this.dtype);
  }

  astype(dtype: DTypeName): NDArray {
    if (dtype === this.dtype) return this.copy();
    const n = this.size;
    const out = allocTypedArray(dtype, n);
    const sourceStride = this.dtype === 'complex64' || this.dtype === 'complex128' ? 2 : 1;
    if (dtype === 'complex64' || dtype === 'complex128') {
      const dst = out as Float32Array | Float64Array;
      if (sourceStride === 2) {
        dst.set(this.data as Float32Array | Float64Array);
      } else {
        for (let i = 0; i < n; ++i) dst[2 * i] = Number(this.data[i]);
      }
    } else if (dtype === 'uint64' || dtype === 'int64') {
      const dst = out as BigInt64Array | BigUint64Array;
      for (let i = 0; i < n; ++i) dst[i] = BigInt(Math.trunc(Number(this.data[i * sourceStride])));
    } else if (dtype === 'bool') {
      const dst = out as Uint8Array;
      for (let i = 0; i < n; ++i) {
        const j = i * sourceStride;
        const nonzero = Number(this.data[j]) !== 0 || (sourceStride === 2 && Number(this.data[j + 1]) !== 0);
        dst[i] = nonzero ? 1 : 0;
      }
    } else {
      const dst = out as Exclude<AnyTypedArray, BigInt64Array | BigUint64Array>;
      for (let i = 0; i < n; ++i) dst[i] = Number(this.data[i * sourceStride]);
    }
    return new NDArray(out, [...this.shape], dtype);
  }

  transpose(axes?: number[]): NDArray {
    const nd = this.ndim;
    const perm = axes ? [...axes] : Array.from({ length: nd }, (_, i) => nd - 1 - i);
    if (perm.length !== nd) {
      throw new Error('axes length must match ndim');
    }
    for (let i = 0; i < nd; ++i) {
      const raw = perm[i];
      if (!Number.isInteger(raw)) {
        throw new Error(`axis ${raw} is out of bounds for array of dimension ${nd}`);
      }
      let a = raw;
      if (a < 0) a += nd;
      if (a < 0 || a >= nd) {
        throw new Error(`axis ${raw} is out of bounds for array of dimension ${nd}`);
      }
      perm[i] = a;
    }
    if (new Set(perm).size !== nd) {
      throw new Error('repeated axis in transpose');
    }

    const newShape = perm.map((a) => this.shape[a]);
    const total = this.size;
    const isComplex = this.dtype === 'complex64' || this.dtype === 'complex128';

    if (total === 0 || nd <= 1 || perm.every((a, i) => a === i)) {
      const out = allocTypedArray(this.dtype, total);
      (out as any).set(this.data as any);
      return new NDArray(out, newShape, this.dtype);
    }

    const out = allocTypedArray(this.dtype, total);
    const src = this.data as any;
    const dst = out as any;

    // Fast 32x32 cache-blocked 2D transpose: (R, C) -> (C, R)
    if (!isComplex && nd === 2 && perm[0] === 1 && perm[1] === 0) {
      const R = this.shape[0];
      const C = this.shape[1];
      const transposeMod = activeTransposeMod;
      if (transposeMod !== null) {
        const rawTranspose = transposeMod._slimcv_transpose_2d_raw;
        const embindTranspose = (transposeMod as any).util_transpose_2d;
        const hasRaw = typeof rawTranspose === 'function';
        const hasEmbind = typeof embindTranspose === 'function';
        if (hasRaw || hasEmbind) {
          const byteLen = total * dtypeItemSize(this.dtype);
          if (byteLen >= 4096) {
            const arena = getOrAllocScratchArena(transposeMod);
            const savedOffset = arena.offset;
            const srcPtr = alignHeapPointer(arena.basePtr + savedOffset, 16);
            const dstPtr = alignHeapPointer(srcPtr + byteLen, 16);
            const endOffset = dstPtr + byteLen - arena.basePtr;
            if (arena.basePtr !== 0 && endOffset <= arena.size) {
              arena.offset = endOffset;
              try {
                transposeMod.HEAPU8.set(bytesOf(this.data), srcPtr);
                const dtCode = dtypeToCode(this.dtype);
                if (hasRaw) {
                  if (rawTranspose.call(transposeMod, srcPtr, dtCode, R, C, dstPtr) === 0) {
                    bytesOf(out).set(transposeMod.HEAPU8.subarray(dstPtr, dstPtr + byteLen));
                    return new NDArray(out, newShape, this.dtype);
                  }
                }
                if (hasEmbind) {
                  embindTranspose.call(transposeMod, srcPtr, dstPtr, dtCode, R, C);
                  bytesOf(out).set(transposeMod.HEAPU8.subarray(dstPtr, dstPtr + byteLen));
                  return new NDArray(out, newShape, this.dtype);
                }
              } finally {
                arena.offset = savedOffset;
              }
            }
          }
        }
      }
      const TILE = 32;
      for (let r0 = 0; r0 < R; r0 += TILE) {
        const rEnd = r0 + TILE < R ? r0 + TILE : R;
        for (let c0 = 0; c0 < C; c0 += TILE) {
          const cEnd = c0 + TILE < C ? c0 + TILE : C;
          for (let r = r0; r < rEnd; ++r) {
            const srcRow = r * C;
            for (let c = c0; c < cEnd; ++c) {
              dst[c * R + r] = src[srcRow + c];
            }
          }
        }
      }
      return new NDArray(out, newShape, this.dtype);
    }

    // Fast 3D paths for common permutations (0,2,1), (1,0,2), (2,0,1)
    if (!isComplex && nd === 3) {
      const D0 = this.shape[0];
      const D1 = this.shape[1];
      const D2 = this.shape[2];
      const p0 = perm[0];
      const p1 = perm[1];
      const p2 = perm[2];

      if (p0 === 0 && p1 === 2 && p2 === 1) {
        const plane = D1 * D2;
        const TILE = 32;
        for (let i = 0; i < D0; ++i) {
          const base = i * plane;
          for (let r0 = 0; r0 < D1; r0 += TILE) {
            const rEnd = r0 + TILE < D1 ? r0 + TILE : D1;
            for (let c0 = 0; c0 < D2; c0 += TILE) {
              const cEnd = c0 + TILE < D2 ? c0 + TILE : D2;
              for (let r = r0; r < rEnd; ++r) {
                const srcRow = base + r * D2;
                for (let c = c0; c < cEnd; ++c) {
                  dst[base + c * D1 + r] = src[srcRow + c];
                }
              }
            }
          }
        }
        return new NDArray(out, newShape, this.dtype);
      }

      if (p0 === 1 && p1 === 0 && p2 === 2) {
        const s0 = D1 * D2;
        const d0Stride = D0 * D2;
        if (D2 >= 16) {
          for (let j = 0; j < D1; ++j) {
            const dstBase = j * d0Stride;
            for (let i = 0; i < D0; ++i) {
              const srcOff = i * s0 + j * D2;
              dst.set(src.subarray(srcOff, srcOff + D2), dstBase + i * D2);
            }
          }
        } else {
          for (let j = 0; j < D1; ++j) {
            const dstBase = j * d0Stride;
            for (let i = 0; i < D0; ++i) {
              const srcOff = i * s0 + j * D2;
              const dstOff = dstBase + i * D2;
              for (let k = 0; k < D2; ++k) {
                dst[dstOff + k] = src[srcOff + k];
              }
            }
          }
        }
        return new NDArray(out, newShape, this.dtype);
      }

      if (p0 === 2 && p1 === 0 && p2 === 1) {
        const planeDst = D0 * D1;
        const planeSrc = D1 * D2;
        if (D2 <= 8) {
          for (let k = 0; k < D2; ++k) {
            const dstPlane = k * planeDst;
            for (let i = 0; i < D0; ++i) {
              const srcRow = i * planeSrc + k;
              const dstRow = dstPlane + i * D1;
              for (let j = 0; j < D1; ++j) {
                dst[dstRow + j] = src[srcRow + j * D2];
              }
            }
          }
        } else {
          const TILE = 32;
          for (let i = 0; i < D0; ++i) {
            const srcPlane = i * planeSrc;
            const dstMid = i * D1;
            for (let j0 = 0; j0 < D1; j0 += TILE) {
              const jEnd = j0 + TILE < D1 ? j0 + TILE : D1;
              for (let k0 = 0; k0 < D2; k0 += TILE) {
                const kEnd = k0 + TILE < D2 ? k0 + TILE : D2;
                for (let j = j0; j < jEnd; ++j) {
                  const srcRow = srcPlane + j * D2;
                  for (let k = k0; k < kEnd; ++k) {
                    dst[k * planeDst + dstMid + j] = src[srcRow + k];
                  }
                }
              }
            }
          }
        }
        return new NDArray(out, newShape, this.dtype);
      }
    }

    // General N-D incremental coordinate transpose (zero integer divisions)
    const oldStrides = this.strides;
    const mappedStrides = new Int32Array(nd);
    for (let d = 0; d < nd; ++d) {
      mappedStrides[d] = oldStrides[perm[d]];
    }
    const coords = new Int32Array(nd);
    let srcIdx = 0;
    if (!isComplex) {
      for (let idx = 0; idx < total; ++idx) {
        dst[idx] = src[srcIdx];
        let d = nd - 1;
        while (d >= 0) {
          coords[d] += 1;
          srcIdx += mappedStrides[d];
          if (coords[d] < newShape[d]) break;
          srcIdx -= newShape[d] * mappedStrides[d];
          coords[d] = 0;
          --d;
        }
      }
    } else {
      for (let idx = 0; idx < total; ++idx) {
        const s2 = srcIdx * 2;
        const d2 = idx * 2;
        dst[d2] = src[s2];
        dst[d2 + 1] = src[s2 + 1];
        let d = nd - 1;
        while (d >= 0) {
          coords[d] += 1;
          srcIdx += mappedStrides[d];
          if (coords[d] < newShape[d]) break;
          srcIdx -= newShape[d] * mappedStrides[d];
          coords[d] = 0;
          --d;
        }
      }
    }
    return new NDArray(out, newShape, this.dtype);
  }

  moveaxis(source: number, destination: number): NDArray {
    const s = source < 0 ? this.ndim + source : source;
    const d = destination < 0 ? this.ndim + destination : destination;
    if (s === d) return this.copy();
    const order = Array.from({ length: this.ndim }, (_, i) => i).filter((x) => x !== s);
    order.splice(d, 0, s);
    return this.transpose(order);
  }

  toArray(): any[] {
    if (this.ndim === 0) return [Number((this.data as any)[0])];
    const build = (dim: number, offset: number): any[] => {
      const len = this.shape[dim];
      const st = this.strides[dim];
      if (dim === this.ndim - 1) {
        const row = new Array(len);
        for (let i = 0; i < len; ++i) {
          const val = (this.data as any)[offset + i * st];
          row[i] = this.dtype === 'bool' ? Boolean(val) : typeof val === 'bigint' ? Number(val) : val;
        }
        return row;
      }
      const res = new Array(len);
      for (let i = 0; i < len; ++i) res[i] = build(dim + 1, offset + i * st);
      return res;
    };
    return build(0, 0);
  }

  toImageData(): { data: Uint8ClampedArray; width: number; height: number } {
    if (this.ndim < 2 || this.ndim > 3) {
      throw new Error('toImageData expects 2D grayscale or 3D RGB/RGBA array');
    }
    const [height, width] = this.shape;
    const ch = this.ndim === 2 ? 1 : this.shape[2];
    const rgba = new Uint8ClampedArray(height * width * 4);
    const scale = this.dtype === 'float32' || this.dtype === 'float64' ? 255 : 1;
    const n = height * width;
    for (let i = 0; i < n; ++i) {
      const r = Math.max(0, Math.min(255, Math.round(Number((this.data as any)[i * ch]) * scale)));
      const g = ch >= 2 ? Math.max(0, Math.min(255, Math.round(Number((this.data as any)[i * ch + 1]) * scale))) : r;
      const b = ch >= 3 ? Math.max(0, Math.min(255, Math.round(Number((this.data as any)[i * ch + 2]) * scale))) : r;
      const a = ch >= 4 ? Math.max(0, Math.min(255, Math.round(Number((this.data as any)[i * ch + 3]) * scale))) : 255;
      rgba[4 * i] = r;
      rgba[4 * i + 1] = g;
      rgba[4 * i + 2] = b;
      rgba[4 * i + 3] = a;
    }
    return { data: rgba, width, height };
  }

  static zeros(shape: number[], dtype: DTypeName = 'float64'): NDArray {
    const n = shape.reduce((a, b) => a * b, 1);
    return new NDArray(allocTypedArray(dtype, n), [...shape], dtype);
  }

  static ones(shape: number[], dtype: DTypeName = 'float64'): NDArray {
    const arr = NDArray.zeros(shape, dtype);
    if (dtype === 'uint64' || dtype === 'int64') {
      (arr.data as BigInt64Array | BigUint64Array).fill(1n);
    } else {
      (arr.data as any).fill(1);
    }
    return arr;
  }

  static fromImageData(imageData: { data: Uint8ClampedArray | Uint8Array; width: number; height: number }): NDArray {
    const out = new Uint8Array(imageData.data.length);
    out.set(imageData.data);
    return new NDArray(out, [imageData.height, imageData.width, 4], 'uint8');
  }

  static from(input: NDArrayInput, shape?: number[], dtype?: DTypeName): NDArray {
    if (input instanceof HeapNDArray) {
      return NDArray.from(input.toNDArray(), shape, dtype);
    }
    if (input instanceof NDArray) {
      return dtype && dtype !== input.dtype ? input.astype(dtype) : input;
    }
    if (ArrayBuffer.isView(input)) {
      const dt = dtype ?? inferDType(input as AnyTypedArray);
      const mult = dt === 'complex64' || dt === 'complex128' ? 2 : 1;
      const resolvedShape = shape ? [...shape] : [Math.floor((input as AnyTypedArray).length / mult)];
      const buf = allocTypedArray(dt, resolvedShape.reduce((a, b) => a * b, 1));
      if (input instanceof Uint8ClampedArray && buf instanceof Uint8Array) {
        buf.set(input);
      } else if (dt === inferDType(input as AnyTypedArray)) {
        (buf as any).set(input as any);
      } else {
        for (let i = 0; i < buf.length; ++i) {
          (buf as any)[i] = dt === 'uint64' || dt === 'int64' ? BigInt(Math.trunc(Number((input as any)[i]))) : Number((input as any)[i]);
        }
      }
      return new NDArray(buf, resolvedShape, dt);
    }
    if (Array.isArray(input)) {
      const dims: number[] = [];
      let cur: any = input;
      while (Array.isArray(cur)) {
        dims.push(cur.length);
        cur = cur[0];
      }
      const flat: number[] = [];
      const walk = (node: any) => {
        if (Array.isArray(node)) {
          for (const c of node) walk(c);
        } else {
          flat.push(Number(node));
        }
      };
      walk(input);
      const dt = dtype ?? 'float64';
      const resolvedShape = shape ?? dims;
      const buf = allocTypedArray(dt, flat.length);
      for (let i = 0; i < flat.length; ++i) {
        (buf as any)[i] = dt === 'bool' ? (flat[i] ? 1 : 0) : dt === 'uint64' || dt === 'int64' ? BigInt(Math.trunc(flat[i])) : flat[i];
      }
      return new NDArray(buf, resolvedShape, dt);
    }
    throw new Error('Unsupported input to NDArray.from');
  }
}

export type NDArrayInput = NDArray | HeapNDArray | AnyTypedArray | Uint8ClampedArray | any[];

let activeTransposeMod: SlimCVWasmModule | null = null;

export function registerWasmTransposeHook(mod: SlimCVWasmModule): void {
  activeTransposeMod = mod;
}

export function unregisterWasmTransposeHook(mod: SlimCVWasmModule): void {
  if (activeTransposeMod === mod) {
    activeTransposeMod = null;
  }
}

function alignHeapPointer(ptr: number, alignment: number): number {
  return Math.ceil(ptr / alignment) * alignment;
}

function bytesOf(data: AnyTypedArray): Uint8Array {
  return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; ++i) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

const heapArrayConstructors = {
  bool: Uint8Array,
  int8: Int8Array,
  uint8: Uint8Array,
  int16: Int16Array,
  uint16: Uint16Array,
  int32: Int32Array,
  uint32: Uint32Array,
  int64: BigInt64Array,
  uint64: BigUint64Array,
  float32: Float32Array,
  float64: Float64Array,
  complex64: Float32Array,
  complex128: Float64Array,
};

type HeapArrayConstructor = new (
  buffer: ArrayBufferLike,
  byteOffset: number,
  length: number,
) => AnyTypedArray;

function heapArrayConstructor(dtype: DTypeName): HeapArrayConstructor {
  const ctor = (heapArrayConstructors as Partial<Record<DTypeName, HeapArrayConstructor>>)[dtype];
  if (ctor === undefined) {
    throw new TypeError(`Unsupported heap array dtype: ${dtype}`);
  }
  return ctor;
}

function heapArraySize(shape: readonly number[]): number {
  let size = 1;
  for (let i = 0; i < shape.length; ++i) {
    const extent = shape[i];
    if (!Number.isSafeInteger(extent) || extent < 0) {
      throw new RangeError(`Invalid shape extent: ${extent}`);
    }
    size *= extent;
    if (!Number.isSafeInteger(size)) {
      throw new RangeError('Heap array size exceeds the safe integer range');
    }
  }
  return size;
}

// Public HeapNDArray views can wrap arbitrary pointers. Only allocations made
// here, still live and with their original storage, are writable plan targets.
type HeapStorage = Pick<HeapNDArray, 'module' | 'ptr' | 'byteLength' | 'dtype' | 'shape' | 'strides'>;
const heapAllocations = new WeakMap<HeapNDArray, HeapStorage>();
const heapFields = ['module', 'ptr', 'byteLength', 'dtype', 'shape', 'strides'] as const;

export function allocatedHeapStorage(value: unknown): HeapStorage | undefined {
  const storage = heapAllocations.get(value as HeapNDArray);
  if (!storage) return;
  if (Object.getPrototypeOf(value) !== HeapNDArray.prototype || Object.hasOwn(value as HeapNDArray, 'data')) {
    throw new TypeError('HeapNDArray storage was modified');
  }
  for (const field of heapFields) {
    if (Object.getOwnPropertyDescriptor(value, field)?.value !== storage[field]) {
      throw new TypeError('HeapNDArray allocation or layout was modified');
    }
  }
  // No getters or proxy traps between checking liveness and native use.
  for (let i = 0; i < storage.shape.length; ++i) {
    if (!Number.isSafeInteger(Object.getOwnPropertyDescriptor(storage.shape, i)?.value) ||
        !Number.isSafeInteger(Object.getOwnPropertyDescriptor(storage.strides, i)?.value)) {
      throw new TypeError('Invalid HeapNDArray layout');
    }
  }
  return storage;
}

type UploadView = AnyTypedArray | Uint8ClampedArray;

// TypedArray.set copies matching lanes (including BigInt and NaN payloads).
// Keep NDArray.from's conversion, padding and length errors for other inputs.
function directUploadType(input: UploadView, dtype?: DTypeName): DTypeName | undefined {
  const storage = inferDType(input);
  if (dtype === undefined || dtype === storage) return storage;
  if (dtype === 'bool' && storage === 'uint8') return dtype;
}

function uploadView(dst: AnyTypedArray, src: UploadView): void {
  // directUploadType pairs bigint lanes only with bigint lanes. TypeScript
  // otherwise intersects the numeric and bigint signatures of TypedArray.set.
  const target = dst as { set(values: ArrayLike<number> | ArrayLike<bigint>): void };
  target.set(src);
}

function allocateAndUpload(mod: SlimCVWasmModule, source: NDArray | HeapNDArray | UploadView,
                           shape: number[], dtype: DTypeName): HeapNDArray {
  const result = HeapNDArray.alloc(mod, shape, dtype);
  try {
    if (ArrayBuffer.isView(source)) uploadView(result.data, source);
    else result.copyFrom(source);
    return result;
  } catch (error) {
    result.dispose();
    throw error;
  }
}

export class HeapNDArray {
  readonly shape: number[];
  readonly strides: number[];
  readonly byteLength: number;

  private readonly elementCount: number;
  private readonly viewLength: number;
  private readonly viewConstructor: HeapArrayConstructor;
  private disposed = false;

  constructor(
    readonly module: SlimCVWasmModule,
    private readonly rawPtr: number,
    readonly ptr: number,
    shape: number[],
    readonly dtype: DTypeName,
    private readonly owned = true,
  ) {
    this.shape = [...shape];
    this.elementCount = heapArraySize(this.shape);
    this.byteLength = this.elementCount * dtypeItemSize(dtype);
    this.viewConstructor = heapArrayConstructor(dtype);
    this.viewLength = this.elementCount * (dtype === 'complex64' || dtype === 'complex128' ? 2 : 1);
    this.strides = computeStrides(this.shape);
  }

  get ndim(): number {
    return this.shape.length;
  }

  get size(): number {
    return this.elementCount;
  }

  get isDisposed(): boolean {
    return this.disposed;
  }

  get data(): AnyTypedArray {
    if (this.disposed) {
      throw new Error('HeapNDArray has been disposed');
    }
    return new this.viewConstructor(this.module.HEAPU8.buffer, this.ptr, this.viewLength);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    heapAllocations.delete(this);
    if (this.owned && this.rawPtr !== 0) {
      this.module._free(this.rawPtr);
    }
  }

  toNDArray(): NDArray {
    return new NDArray(this.data.slice(), this.shape.slice(), this.dtype);
  }

  copy(): HeapNDArray {
    return HeapNDArray.from(this.module, this);
  }

  copyFrom(input: NDArrayInput): void {
    if (this.disposed) {
      throw new Error('HeapNDArray has been disposed');
    }
    if (ArrayBuffer.isView(input) && input.length === this.elementCount &&
        directUploadType(input, this.dtype) && this.shape.reduce((a, b) => a * b, 1) === input.length) {
      uploadView(this.data, input);
      return;
    }
    const source = input instanceof NDArray || input instanceof HeapNDArray
      ? input
      : NDArray.from(input, this.shape, this.dtype);
    if (!sameShape(source.shape, this.shape)) {
      throw new RangeError('Input shape does not match the heap array shape');
    }
    const converted = source.dtype === this.dtype
      ? source
      : (source instanceof HeapNDArray ? source.toNDArray() : source).astype(this.dtype);
    bytesOf(this.data).set(bytesOf(converted.data));
  }

  static alloc(
    mod: SlimCVWasmModule,
    shape: number[],
    dtype: DTypeName = 'float64',
    zeroInit = false,
  ): HeapNDArray {
    const byteLength = heapArraySize(shape) * dtypeItemSize(dtype);
    if (!Number.isSafeInteger(byteLength + 15)) {
      throw new RangeError('Heap array byte length exceeds the safe integer range');
    }
    const rawPtr = byteLength === 0 ? 0 : mod._malloc(byteLength + 15);
    if (byteLength !== 0 && rawPtr === 0) {
      throw new Error(`Could not allocate ${byteLength} bytes for HeapNDArray`);
    }
    const ptr = alignHeapPointer(rawPtr, 16);
    try {
      const result = new HeapNDArray(mod, rawPtr, ptr, shape, dtype);
      if (result.byteLength !== byteLength) throw new RangeError('Heap array shape changed during allocation');
      heapAllocations.set(result, { module: mod, ptr, byteLength, dtype, shape: result.shape, strides: result.strides });
      if (zeroInit && byteLength > 0) {
        mod.HEAPU8.fill(0, ptr, ptr + byteLength);
      }
      return result;
    } catch (error) {
      if (rawPtr !== 0) {
        mod._free(rawPtr);
      }
      throw error;
    }
  }

  static zeros(
    mod: SlimCVWasmModule,
    shape: number[],
    dtype: DTypeName = 'float64',
  ): HeapNDArray {
    return HeapNDArray.alloc(mod, shape, dtype, true);
  }

  static from(
    mod: SlimCVWasmModule,
    input: NDArrayInput,
    shape?: number[],
    dtype?: DTypeName,
  ): HeapNDArray {
    if (input instanceof HeapNDArray && input.isDisposed) {
      throw new Error('HeapNDArray has been disposed');
    }
    // A view into this heap may detach or change length on allocation.
    // Other matching views can be uploaded straight into their final storage.
    if (ArrayBuffer.isView(input) && input.buffer !== mod.HEAPU8.buffer) {
      const dt = directUploadType(input, dtype);
      if (dt) {
        shape = shape ? [...shape] : [input.length];
        if (shape.reduce((a, b) => a * b, 1) === input.length) {
          return allocateAndUpload(mod, input, shape, dt);
        }
      }
    }
    let source: NDArray | HeapNDArray = input instanceof HeapNDArray &&
      shape === undefined &&
      (dtype === undefined || dtype === input.dtype)
      ? input
      : NDArray.from(input, shape, dtype);

    // Allocation can grow memory and detach a view supplied by the caller.
    if (source instanceof NDArray && source.data.buffer === mod.HEAPU8.buffer) {
      source = new NDArray(source.data.slice(), source.shape.slice(), source.dtype);
    }

    return allocateAndUpload(mod, source, source.shape, source.dtype);
  }
}

export function asNDArray(input: NDArrayInput, shape?: number[], dtype?: DTypeName): NDArray {
  return NDArray.from(input, shape, dtype);
}

const SCRATCH_ARENA_BYTES = 8 * 1024 * 1024;
const META_SLOT_BYTES = 256;
const MAX_POOLED_NDIM = 8;
const MAX_POOL_PER_NDIM = 16;
const EMPTY_SHAPE: readonly number[] = [];

interface ScratchArena {
  basePtr: number;
  size: number;
  metaPtr: number;
  offset: number;
}

interface ShapeVecHandle {
  vec: any;
  lastShape: number[];
}

interface ValueVecHandle {
  vec: any;
  lastVals: number[];
}

type VecPools<T> = WeakMap<SlimCVWasmModule, Map<number, T[]>>;

const scratchArenas = new WeakMap<SlimCVWasmModule, ScratchArena>();
const shapeVecPools: VecPools<ShapeVecHandle> = new WeakMap();
const doubleVecPools: VecPools<ValueVecHandle> = new WeakMap();
const intVecPools: VecPools<ValueVecHandle> = new WeakMap();

function makeScratchArena(basePtr: number, size: number): ScratchArena {
  const metaPtr = basePtr === 0 ? 0 : alignHeapPointer(basePtr, 8);
  const offset = basePtr === 0 ? 0 : metaPtr - basePtr + META_SLOT_BYTES;
  return { basePtr, size, metaPtr, offset };
}

function getOrAllocScratchArena(mod: SlimCVWasmModule): ScratchArena {
  let arena = scratchArenas.get(mod);
  if (arena !== undefined) {
    return arena;
  }
  const basePtr = mod._malloc(SCRATCH_ARENA_BYTES);
  arena = basePtr ? makeScratchArena(basePtr, SCRATCH_ARENA_BYTES) : makeScratchArena(0, 0);
  scratchArenas.set(mod, arena);
  return arena;
}

function makeVectorFromScratch(
  mod: SlimCVWasmModule,
  arr: readonly number[],
  kind: 'double' | 'int',
): any {
  const makeVec = kind === 'double'
    ? (mod as any).makeVecDoubleFromPtr
    : (mod as any).makeVecIntFromPtr;
  if (typeof makeVec !== 'function') {
    return undefined;
  }
  const arena = getOrAllocScratchArena(mod);
  if (arena.basePtr === 0) {
    return undefined;
  }
  const savedOffset = arena.offset;
  const elementBytes = kind === 'double' ? 8 : 4;
  const ptr = alignHeapPointer(arena.basePtr + savedOffset, elementBytes);
  const endOffset = ptr - arena.basePtr + arr.length * elementBytes;
  if (endOffset > arena.size) {
    return undefined;
  }
  arena.offset = endOffset;
  try {
    const buffer = mod.HEAPU8.buffer;
    const values = kind === 'double'
      ? new Float64Array(buffer, ptr, arr.length)
      : new Int32Array(buffer, ptr, arr.length);
    values.set(arr);
    return makeVec.call(mod, ptr, arr.length);
  } finally {
    arena.offset = savedOffset;
  }
}

export function toVecDouble(mod: SlimCVWasmModule, arr: readonly number[], allowScratch = true): any {
  if (allowScratch && arr.length >= 4) {
    const bulkVec = makeVectorFromScratch(mod, arr, 'double');
    if (bulkVec !== undefined) return bulkVec;
  }
  const v = new mod.VectorDouble();
  try {
    for (let i = 0; i < arr.length; ++i) v.push_back(arr[i]);
    return v;
  } catch (error) {
    v.delete();
    throw error;
  }
}

export function toVecInt(mod: SlimCVWasmModule, arr: readonly number[], allowScratch = true): any {
  if (allowScratch && arr.length >= 4) {
    const bulkVec = makeVectorFromScratch(mod, arr, 'int');
    if (bulkVec !== undefined) return bulkVec;
  }
  const v = new mod.VectorInt();
  for (let i = 0; i < arr.length; ++i) v.push_back(arr[i] | 0);
  return v;
}

export function toVecString(mod: SlimCVWasmModule, arr: readonly string[]): any {
  const v = new mod.VectorString();
  for (let i = 0; i < arr.length; ++i) v.push_back(arr[i]);
  return v;
}

function vecStack<T>(pools: VecPools<T>, mod: SlimCVWasmModule, length: number): T[] | undefined {
  if (length > MAX_POOLED_NDIM) return undefined;
  let byLength = pools.get(mod);
  if (byLength === undefined) {
    byLength = new Map();
    pools.set(mod, byLength);
  }
  let stack = byLength.get(length);
  if (stack === undefined) {
    stack = [];
    byLength.set(length, stack);
  }
  return stack;
}

function takeVec<T extends { vec: any }>(
  stack: T[] | undefined,
  values: readonly number[],
  cachedValues: (entry: T) => number[],
  create: () => T,
): T {
  if (stack === undefined || stack.length === 0) {
    return create();
  }
  const match = stack.findIndex((entry) => sameShape(cachedValues(entry), values));
  if (match >= 0) {
    const entry = stack[match];
    const last = stack.pop()!;
    if (match < stack.length) {
      stack[match] = last;
    }
    return entry;
  }
  const entry = stack.pop()!;
  const cached = cachedValues(entry);
  try {
    for (let i = 0; i < values.length; ++i) {
      const value = values[i];
      if (cached[i] !== value) {
        entry.vec.set(i, value);
        cached[i] = value;
      }
    }
    return entry;
  } catch (error) {
    entry.vec.delete();
    throw error;
  }
}

function returnVec<T extends { vec: any }>(stack: T[] | undefined, entry: T): void {
  if (stack === undefined || stack.length >= MAX_POOL_PER_NDIM) {
    entry.vec.delete();
  } else {
    stack.push(entry);
  }
}

function acquireShapeVec(mod: SlimCVWasmModule, shape: readonly number[]): ShapeVecHandle {
  return takeVec(
    vecStack(shapeVecPools, mod, shape.length),
    shape,
    (entry) => entry.lastShape,
    () => {
      const lastShape = Array.from(shape);
      return { vec: toVecDouble(mod, lastShape, false), lastShape };
    },
  );
}

function releaseShapeVec(mod: SlimCVWasmModule, handle: ShapeVecHandle): void {
  returnVec(shapeVecPools.get(mod)?.get(handle.lastShape.length), handle);
}

function withPooledValueVec<T>(
  mod: SlimCVWasmModule,
  arr: readonly number[],
  pools: VecPools<ValueVecHandle>,
  create: (mod: SlimCVWasmModule, values: number[]) => any,
  normalize: ((v: number) => number) | null,
  fn: (vec: any) => T,
): T {
  const stack = vecStack(pools, mod, arr.length);
  const normalized = normalize ? arr.map(normalize) : arr;
  const entry = takeVec(stack, normalized, (handle) => handle.lastVals, () => {
    const lastVals = Array.from(normalized);
    return { vec: create(mod, lastVals), lastVals };
  });
  try {
    return fn(entry.vec);
  } finally {
    const currentStack = pools.get(mod)?.get(arr.length);
    returnVec(currentStack === stack ? stack : undefined, entry);
  }
}

export function withPooledVecDouble<T>(
  mod: SlimCVWasmModule,
  arr: readonly number[],
  fn: (vec: any) => T,
): T {
  return withPooledValueVec(mod, arr, doubleVecPools, toVecDouble, null, fn);
}

export function withPooledVecInt<T>(
  mod: SlimCVWasmModule,
  arr: readonly number[],
  fn: (vec: any) => T,
): T {
  return withPooledValueVec(mod, arr, intVecPools, toVecInt, (v) => v | 0, fn);
}

function releaseVecPool<T extends { vec: any }>(pools: VecPools<T>, mod: SlimCVWasmModule): void {
  const byLength = pools.get(mod);
  pools.delete(mod);
  if (byLength !== undefined) {
    for (const stack of byLength.values()) {
      for (let i = 0; i < stack.length; ++i) {
        try {
          stack[i].vec.delete();
        } catch {
          // ignore if module runtime already torn down
        }
      }
      stack.length = 0;
    }
  }
}

export function releaseScratchArena(mod: SlimCVWasmModule): void {
  releaseVecPool(shapeVecPools, mod);
  releaseVecPool(doubleVecPools, mod);
  releaseVecPool(intVecPools, mod);
  const arena = scratchArenas.get(mod);
  if (arena !== undefined) {
    scratchArenas.delete(mod);
    if (arena.basePtr) {
      const ptr = arena.basePtr;
      arena.basePtr = 0;
      arena.size = 0;
      arena.metaPtr = 0;
      arena.offset = 0;
      mod._free(ptr);
    }
  }
}

// Allocate WASM heap buffer via per-module 8 MiB stack bump scratch arena (with _malloc fallback),
// copy input array bytes safely (works with SharedArrayBuffer under pthreads),
// execute callback, and always restore stack offset / free fallback buffer in finally.
export function withInputBuffer<T>(
  mod: SlimCVWasmModule,
  input: NDArrayInput,
  fn: (ptr: number, dtypeCode: number, shapeVec: any, arr: NDArray) => T,
): T {
  if (input instanceof HeapNDArray) {
    if (input.isDisposed) {
      throw new Error('HeapNDArray has been disposed');
    }
    if (input.module === mod) {
      const shapeHandle = acquireShapeVec(mod, input.shape);
      try {
        return fn(input.ptr, dtypeToCode(input.dtype), shapeHandle.vec, input as any);
      } finally {
        releaseShapeVec(mod, shapeHandle);
      }
    }
    input = input.toNDArray();
  }

  const arr = asNDArray(input);
  const byteLen = Math.max(1, arr.data.byteLength);
  const arena = getOrAllocScratchArena(mod);
  const savedOffset = arena.offset;
  const arenaPtr = alignHeapPointer(arena.basePtr + savedOffset, 16);
  const endOffset = arenaPtr - arena.basePtr + byteLen;
  let heapPtr = 0;
  try {
    let ptr = arenaPtr;
    if (arena.basePtr !== 0 && endOffset <= arena.size) {
      arena.offset = endOffset;
    } else {
      heapPtr = mod._malloc(byteLen);
      if (!heapPtr) throw new Error(`WASM _malloc(${byteLen}) failed`);
      ptr = heapPtr;
    }
    const shapeHandle = acquireShapeVec(mod, arr.shape);
    try {
      if (arr.data.byteLength > 0) {
        mod.HEAPU8.set(bytesOf(arr.data), ptr);
      }
      return fn(ptr, dtypeToCode(arr.dtype), shapeHandle.vec, arr);
    } finally {
      releaseShapeVec(mod, shapeHandle);
    }
  } finally {
    arena.offset = savedOffset;
    if (heapPtr) mod._free(heapPtr);
  }
}

interface OutputArrayMetadata {
  dtype: DTypeName;
  ptr: number;
  byteLength: number;
  numel: number;
  shape: number[];
}

function readOutputMetadata(mod: SlimCVWasmModule, wasmArr: any): OutputArrayMetadata {
  if (typeof wasmArr.metaInto === 'function') {
    const arena = getOrAllocScratchArena(mod);
    if (arena.metaPtr !== 0) {
      const ndim = wasmArr.metaInto(arena.metaPtr, 24);
      if (ndim >= 0) {
        const f64 = mod.HEAPF64;
        const base = arena.metaPtr / Float64Array.BYTES_PER_ELEMENT;
        const shape = new Array<number>(ndim);
        for (let i = 0; i < ndim; ++i) {
          shape[i] = f64[base + 5 + i];
        }
        return {
          dtype: codeToDType(f64[base]),
          ptr: f64[base + 2],
          byteLength: f64[base + 3],
          numel: f64[base + 4],
          shape,
        };
      }
    }
  }

  const dtype = codeToDType(wasmArr.dtypeCode());
  const ndim = wasmArr.ndim();
  const shape = new Array<number>(ndim);
  for (let i = 0; i < ndim; ++i) {
    shape[i] = wasmArr.shapeAt(i);
  }
  return {
    dtype,
    ptr: wasmArr.dataPtr(),
    byteLength: wasmArr.byteLength(),
    numel: wasmArr.numel(),
    shape,
  };
}

export function readOutputArray(mod: SlimCVWasmModule, wasmArr: any, out?: NDArray): NDArray {
  try {
    const { dtype, ptr, byteLength, numel, shape } = readOutputMetadata(mod, wasmArr);
    if (out !== undefined) {
      if (out.dtype !== dtype || !sameShape(out.shape, shape) || out.data.byteLength !== byteLength) {
        throw new RangeError('Output array must match the result dtype, shape and byte length');
      }
      if (byteLength > 0 && ptr) {
        bytesOf(out.data).set(mod.HEAPU8.subarray(ptr, ptr + byteLength));
      }
      return out;
    }

    if (byteLength > 0 && ptr) {
      const copied = mod.HEAPU8.slice(ptr, ptr + byteLength);
      const ctor = heapArrayConstructor(dtype);
      const mult = dtype === 'complex64' || dtype === 'complex128' ? 2 : 1;
      return new NDArray(new ctor(copied.buffer, 0, numel * mult), shape, dtype);
    }
    return new NDArray(allocTypedArray(dtype, numel), shape, dtype);
  } finally {
    wasmArr.delete();
  }
}

export function readOutputHeapArray(mod: SlimCVWasmModule, wasmArr: any, out?: HeapNDArray): HeapNDArray {
  try {
    const { dtype, ptr, byteLength, shape } = readOutputMetadata(mod, wasmArr);
    if (
      out !== undefined &&
      !out.isDisposed &&
      out.module === mod &&
      out.dtype === dtype &&
      sameShape(out.shape, shape) &&
      out.byteLength === byteLength
    ) {
      if (byteLength > 0 && ptr) {
        mod.HEAPU8.copyWithin(out.ptr, ptr, ptr + byteLength);
      }
      return out;
    }

    const result = HeapNDArray.alloc(mod, shape, dtype, false);
    if (byteLength > 0 && ptr) {
      mod.HEAPU8.copyWithin(result.ptr, ptr, ptr + byteLength);
    }
    return result;
  } finally {
    wasmArr.delete();
  }
}

function formatExceptionMessage(msg: unknown): string | null {
  if (Array.isArray(msg)) {
    const parts = msg.filter((x): x is string => typeof x === 'string' && x.length > 0);
    return parts.length > 0 ? parts.join(': ') : null;
  }
  if (typeof msg === 'string' && msg.length > 0) {
    return msg;
  }
  return null;
}

export function translateWasmError(mod: SlimCVWasmModule, err: unknown): Error {
  if (err instanceof Error) return err;
  if (typeof mod?.getExceptionMessage === 'function') {
    try {
      const formatted = formatExceptionMessage(mod.getExceptionMessage(err));
      if (formatted !== null) {
        return new Error(formatted);
      }
    } catch {
      // fall through
    }
    if (err !== null && typeof err === 'object' && typeof (err as any).excPtr === 'number') {
      try {
        const formatted = formatExceptionMessage(mod.getExceptionMessage((err as any).excPtr));
        if (formatted !== null) {
          return new Error(formatted);
        }
      } catch {
        // fall through
      }
    }
  }
  if (err !== null && typeof err === 'object') {
    const maybeMsg = (err as any).message;
    const formatted = formatExceptionMessage(maybeMsg);
    if (formatted !== null) {
      const maybeName = (err as any).name;
      return new Error(
        typeof maybeName === 'string' && maybeName.length > 0 && !formatted.startsWith(`${maybeName}:`)
          ? `${maybeName}: ${formatted}`
          : formatted,
      );
    }
  }
  return new Error(String(err));
}

export function createWasmCaller(mod: SlimCVWasmModule): <T>(fn: () => T) => T {
  return (fn) => {
    try {
      return fn();
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  };
}

export function withWasmInput<T>(
  mod: SlimCVWasmModule,
  input: NDArrayInput,
  fn: (ptr: number, dtypeCode: number, shapeVec: any, arr: NDArray) => T,
): T {
  try {
    return withInputBuffer(mod, input, fn);
  } catch (err) {
    throw translateWasmError(mod, err);
  }
}

export function callRawArrayOp(
  mod: SlimCVWasmModule,
  input: NDArrayInput,
  outDType: DTypeName,
  outShape: readonly number[],
  outTarget: NDArray | undefined | null,
  fn: (
    inPtr: number,
    inDtCode: number,
    outPtr: number,
    outDtCode: number,
    metaPtr: number,
    inArr: NDArray,
  ) => number,
): NDArray | null {
  let outNumel = 1;
  for (let i = 0; i < outShape.length; ++i) {
    outNumel *= outShape[i];
  }
  const outByteLen = outNumel * dtypeItemSize(outDType);
  if (outTarget !== undefined && outTarget !== null) {
    if (
      outTarget.dtype !== outDType ||
      !sameShape(outTarget.shape, outShape) ||
      outTarget.data.byteLength !== outByteLen
    ) {
      return null;
    }
  }

  let heapPtr = 0;
  let arr: NDArray;
  let inDType: DTypeName;
  if (input instanceof HeapNDArray) {
    if (input.isDisposed) {
      throw new Error('HeapNDArray has been disposed');
    }
    if (input.module === mod) {
      heapPtr = input.ptr;
      inDType = input.dtype;
      arr = input as any;
    } else {
      arr = input.toNDArray();
      inDType = arr.dtype;
    }
  } else {
    arr = asNDArray(input);
    inDType = arr.dtype;
  }

  const inCopyBytes = heapPtr !== 0 ? 0 : arr.data.byteLength;
  const needInAlloc = heapPtr === 0 ? Math.max(1, inCopyBytes) : 0;
  const needOutAlloc = Math.max(1, outByteLen);
  const arena = getOrAllocScratchArena(mod);
  const savedOffset = arena.offset;
  let inPtr = heapPtr;
  let outPtr = 0;
  let fromArena = false;
  let mallocIn = 0;
  let mallocOut = 0;

  if (arena.basePtr !== 0) {
    let cursor = arena.basePtr + savedOffset;
    if (needInAlloc > 0) {
      inPtr = alignHeapPointer(cursor, 16);
      cursor = inPtr + needInAlloc;
    }
    outPtr = alignHeapPointer(cursor, 16);
    const nextOffset = outPtr + needOutAlloc - arena.basePtr;
    if (nextOffset <= arena.size) {
      arena.offset = nextOffset;
      fromArena = true;
    }
  }

  if (!fromArena) {
    if (needInAlloc > 0) {
      mallocIn = mod._malloc(needInAlloc);
      if (!mallocIn) {
        throw new Error(`WASM _malloc(${needInAlloc}) failed`);
      }
      inPtr = mallocIn;
    }
    mallocOut = mod._malloc(needOutAlloc);
    if (!mallocOut) {
      if (mallocIn) mod._free(mallocIn);
      throw new Error(`WASM _malloc(${needOutAlloc}) failed`);
    }
    outPtr = mallocOut;
  }

  try {
    if (inCopyBytes > 0) {
      mod.HEAPU8.set(bytesOf(arr.data), inPtr);
    }
    const rc = fn(inPtr, dtypeToCode(inDType), outPtr, dtypeToCode(outDType), arena.metaPtr, arr);
    if (rc !== 0) {
      return null;
    }
    if (outTarget !== undefined && outTarget !== null) {
      if (outByteLen > 0) {
        bytesOf(outTarget.data).set(mod.HEAPU8.subarray(outPtr, outPtr + outByteLen));
      }
      return outTarget;
    }
    const outData = allocTypedArray(outDType, outNumel);
    if (outByteLen > 0) {
      bytesOf(outData).set(mod.HEAPU8.subarray(outPtr, outPtr + outByteLen));
    }
    return new NDArray(outData, outShape.slice(), outDType);
  } finally {
    if (fromArena) {
      arena.offset = savedOffset;
    } else {
      if (mallocOut) mod._free(mallocOut);
      if (mallocIn) mod._free(mallocIn);
    }
  }
}

export function withOptionalInputBuffer<T>(
  mod: SlimCVWasmModule,
  input: NDArrayInput | null | undefined,
  fn: (ptr: number, dtypeCode: number, shapeVec: any, arr: NDArray | null) => T,
): T {
  if (input === null || input === undefined) {
    const emptyHandle = acquireShapeVec(mod, EMPTY_SHAPE);
    try {
      return fn(0, -1, emptyHandle.vec, null);
    } finally {
      releaseShapeVec(mod, emptyHandle);
    }
  }
  return withInputBuffer(mod, input, (ptr, dt, sh, arr) => fn(ptr, dt, sh, arr));
}

export function readOutputArrayList(mod: SlimCVWasmModule, vecWasmArr: any): NDArray[] {
  const out: NDArray[] = [];
  try {
    const n = vecWasmArr.size();
    for (let i = 0; i < n; ++i) {
      out.push(readOutputArray(mod, vecWasmArr.get(i)));
    }
  } finally {
    vecWasmArr.delete();
  }
  return out;
}
