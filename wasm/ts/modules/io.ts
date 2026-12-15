import { getNodeBuiltin } from '../helpers.js';
import {
  NDArray,
  type NDArrayInput,
  asNDArray,
  dtypeToCode,
  readOutputArray,
  toVecDouble,
  translateWasmError,
  withInputBuffer,
  withWasmInput,
} from '../ndarray.js';
import { AnyTypedArray, DTypeName, SlimCVWasmModule } from '../types.js';

export type ImageSource = string | Uint8Array | ArrayBuffer | NDArray;
export type NDArrayLike = NDArrayInput;
export type ImageFormat =
  | 'png'
  | 'jpg'
  | 'jpeg'
  | 'tif'
  | 'tiff'
  | 'hdr'
  | 'exr'
  | 'bmp'
  | 'pgm'
  | 'ppm'
  | 'pnm';

export interface SiftFeature {
  row: number;
  column: number;
  scale: number;
  orientation: number;
  data: Float64Array;
}

export interface SurfFeature {
  column: number;
  row: number;
  second_moment: [number, number, number];
  sign: number;
  data: Float64Array;
}

export interface ImsaveOptions {
  check_contrast?: boolean;
  format?: ImageFormat;
  plugin?: string;
  compression_level?: number;
  quality?: number;
  subsampling?: string;
  compression?: string;
  pixel_type?: string;
}

const MAX_NETPBM_PIXELS = 64 * 1024 * 1024;

const SUPPORTED_EXT_MAP: Record<string, ImageFormat> = {
  png: 'png',
  jpg: 'jpg',
  jpeg: 'jpeg',
  tif: 'tif',
  tiff: 'tiff',
  hdr: 'hdr',
  exr: 'exr',
  bmp: 'bmp',
  pgm: 'pgm',
  ppm: 'ppm',
  pnm: 'pnm',
};

function toByteArray(data: Uint8Array | ArrayBuffer): Uint8Array {
  if (data instanceof Uint8Array) return data;
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  throw new TypeError('Expected Uint8Array or ArrayBuffer');
}

function startsWithAscii(bytes: Uint8Array, prefix: string): boolean {
  if (bytes.length < prefix.length) return false;
  for (let i = 0; i < prefix.length; ++i) {
    if (bytes[i] !== prefix.charCodeAt(i)) return false;
  }
  return true;
}

function globMatch(pattern: string, candidate: string): boolean {
  const escaped = pattern
    .replace(/[.+^${}()|[\]\\]/g, '\\$&')
    .replace(/\*/g, '.*')
    .replace(/\?/g, '.');
  return new RegExp(`^${escaped}$`).test(candidate);
}

export function createIoModule(mod: SlimCVWasmModule) {
  const image_stack: NDArray[] = [];
  const virtualFiles = new Map<string, Uint8Array>();

  function readSourceBytes(fname: string | Uint8Array | ArrayBuffer): Uint8Array {
    if (fname instanceof Uint8Array) return fname;
    if (fname instanceof ArrayBuffer) return new Uint8Array(fname);
    if (typeof fname !== 'string') {
      throw new TypeError('Expected file path string, Uint8Array, or ArrayBuffer');
    }
    const vfs = virtualFiles.get(fname);
    if (vfs) return vfs;

    if (fname.startsWith('data:')) {
      const comma = fname.indexOf(',');
      if (comma !== -1) {
        const meta = fname.slice(0, comma);
        const body = fname.slice(comma + 1);
        if (meta.includes(';base64')) {
          const bin = atob(body);
          const out = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; ++i) out[i] = bin.charCodeAt(i);
          return out;
        }
        return new TextEncoder().encode(decodeURIComponent(body));
      }
    }

    const fs = getNodeBuiltin<typeof import('node:fs')>('node:fs');
    if (fs) {
      const buf = fs.readFileSync(fname);
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    throw new Error(`Cannot read file '${fname}' in this environment; pass Uint8Array or save to virtual path first`);
  }

  function decodePtrLen(
    data: Uint8Array | ArrayBuffer,
    fn: (ptr: number, len: number) => any,
  ): NDArray {
    const bytes = toByteArray(data);
    if (bytes.byteLength === 0) {
      throw new Error('Cannot decode empty image buffer');
    }
    const ptr = mod._malloc(bytes.byteLength);
    if (!ptr) {
      throw new Error(`WASM _malloc(${bytes.byteLength}) failed`);
    }
    try {
      mod.HEAPU8.set(bytes, ptr);
      return readOutputArray(mod, fn(ptr, bytes.byteLength));
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      mod._free(ptr);
    }
  }

  function decodeByteBuffer(
    data: Uint8Array | ArrayBuffer,
    fn: (ptr: number, dt: number, sh: any) => any,
  ): NDArray {
    const bytes = toByteArray(data);
    if (bytes.byteLength === 0) {
      throw new Error('Cannot decode empty image buffer');
    }
    return withWasmInput(mod, bytes, (p, dt, sh) => readOutputArray(mod, fn(p, dt, sh)));
  }

  function encodeWithWasm(
    image: NDArrayLike,
    fn: (ptr: number, dt: number, sh: any) => any,
  ): Uint8Array {
    const encoded = withWasmInput(mod, image, (p, dt, sh) => readOutputArray(mod, fn(p, dt, sh)));
    return encoded.data as Uint8Array;
  }

  function decode_png(data: Uint8Array | ArrayBuffer): NDArray {
    return decodePtrLen(data, (p, n) => mod.io_decode_png(p, n, false));
  }

  function encode_png(image: NDArrayLike, compression_level = 6): Uint8Array {
    return encodeWithWasm(image, (p, dt, sh) => mod.io_encode_png(p, dt, sh, compression_level));
  }

  function decode_jpeg(data: Uint8Array | ArrayBuffer): NDArray {
    return decodePtrLen(data, (p, n) => mod.io_decode_jpeg(p, n));
  }

  function encode_jpeg(image: NDArrayLike, quality = 90, subsampling = '420'): Uint8Array {
    return encodeWithWasm(image, (p, dt, sh) => mod.io_encode_jpeg(p, dt, sh, quality, subsampling));
  }

  function decode_tiff(data: Uint8Array | ArrayBuffer): NDArray {
    return decodeByteBuffer(data, (p, dt, sh) => mod.io_decode_tiff(p, dt, sh, false));
  }

  function encode_tiff(image: NDArrayLike, compression = 'none'): Uint8Array {
    return encodeWithWasm(image, (p, dt, sh) => mod.io_encode_tiff(p, dt, sh, compression));
  }

  function decode_hdr(data: Uint8Array | ArrayBuffer): NDArray {
    return decodeByteBuffer(data, (p, dt, sh) => mod.io_decode_hdr(p, dt, sh));
  }

  function encode_hdr(image: NDArrayLike): Uint8Array {
    return encodeWithWasm(image, (p, dt, sh) => mod.io_encode_hdr(p, dt, sh));
  }

  function decode_exr(data: Uint8Array | ArrayBuffer): NDArray {
    return decodeByteBuffer(data, (p, dt, sh) => mod.io_decode_exr(p, dt, sh));
  }

  function encode_exr(image: NDArrayLike, pixel_type = 'half', compression = 'rle'): Uint8Array {
    return encodeWithWasm(image, (p, dt, sh) => mod.io_encode_exr(p, dt, sh, pixel_type, compression));
  }

  function decodeBytes(bytes: Uint8Array, as_gray = false): NDArray {
    if (bytes.byteLength === 0) {
      throw new Error('Cannot decode empty image buffer');
    }
    let decoded: NDArray;
    if (bytes.length >= 4 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
      return decodePtrLen(bytes, (p, n) => mod.io_decode_png(p, n, as_gray));
    } else if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
      decoded = decode_jpeg(bytes);
    } else if (
      bytes.length >= 4 &&
      ((bytes[0] === 0x49 && bytes[1] === 0x49 && bytes[2] === 0x2a && bytes[3] === 0x00) ||
        (bytes[0] === 0x4d && bytes[1] === 0x4d && bytes[2] === 0x00 && bytes[3] === 0x2a))
    ) {
      // The decoder distinguishes a grayscale stack from an image with a channel axis.
      return decodeByteBuffer(bytes, (p, dt, sh) => mod.io_decode_tiff(p, dt, sh, as_gray));
    } else if (startsWithAscii(bytes, '#?RADIANCE') || startsWithAscii(bytes, '#?RGBE')) {
      decoded = decode_hdr(bytes);
    } else if (bytes.length >= 4 && bytes[0] === 0x76 && bytes[1] === 0x2f && bytes[2] === 0x31 && bytes[3] === 0x01) {
      decoded = decode_exr(bytes);
    } else if (bytes.length >= 2 && bytes[0] === 0x42 && bytes[1] === 0x4d) {
      decoded = decodePtrLen(bytes, (p, n) => mod.io_decode_bmp(p, n));
    } else if (
      bytes.length >= 2 &&
      bytes[0] === 0x50 &&
      (bytes[1] === 0x32 || bytes[1] === 0x33 || bytes[1] === 0x35 || bytes[1] === 0x36)
    ) {
      decoded = decodePtrLen(bytes, (p, n) => mod.io_decode_netpbm(p, n, MAX_NETPBM_PIXELS));
    } else {
      throw new Error(
        'Unsupported image format (supported formats: PNG, JPEG, TIFF, Radiance HDR, OpenEXR, BMP, Netpbm P2/P3/P5/P6)',
      );
    }

    if (as_gray && decoded.ndim === 3 && (decoded.shape[2] === 3 || decoded.shape[2] === 4)) {
      return withWasmInput(mod, decoded, (p, dt, sh) =>
        readOutputArray(mod, mod.io_rgb2gray_f64(p, dt, sh)),
      );
    }
    return decoded;
  }

  function imdecode(data: Uint8Array | ArrayBuffer, as_gray = false): NDArray {
    return decodeBytes(toByteArray(data), as_gray);
  }

  function imread(
    fname: string | Uint8Array | ArrayBuffer,
    as_gray = false,
    _plugin?: any,
    _plugin_args?: Record<string, any>,
  ): NDArray {
    const bytes = readSourceBytes(fname);
    return decodeBytes(bytes, as_gray);
  }

  function encodeImageBytes(arrInput: NDArrayLike, format: 'pgm' | 'ppm' | 'pnm' | 'bmp'): Uint8Array {
    let arr = asNDArray(arrInput);
    if (arr.dtype !== 'uint8') {
      arr = withInputBuffer(mod, arr, (p, dt, sh) =>
        readOutputArray(mod, mod.util_convert(p, dt, sh, dtypeToCode('uint8'), 0)),
      );
    }
    try {
      const encoded = withInputBuffer(mod, arr, (p, dt, sh) => {
        if (format === 'bmp') {
          return readOutputArray(mod, mod.io_encode_bmp(p, dt, sh));
        }
        return readOutputArray(mod, mod.io_encode_netpbm(p, dt, sh));
      });
      return new Uint8Array(encoded.data as Uint8Array);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function imencode(ext: string, image: NDArrayLike, options?: Record<string, any>): Uint8Array {
    if (typeof ext !== 'string') {
      throw new TypeError('imencode expects a format extension string');
    }
    const key = ext.trim().toLowerCase().replace(/^\./, '');
    const fmt = SUPPORTED_EXT_MAP[key];
    if (!fmt) {
      throw new Error(`Unsupported image format extension: '${ext}'`);
    }
    const opts = options ?? {};
    switch (fmt) {
      case 'png':
        return encode_png(image, opts.compression_level ?? 6);
      case 'jpg':
      case 'jpeg':
        return encode_jpeg(image, opts.quality ?? 90, opts.subsampling ?? '420');
      case 'tif':
      case 'tiff':
        return encode_tiff(image, opts.compression ?? 'none');
      case 'hdr':
        return encode_hdr(image);
      case 'exr':
        return encode_exr(image, opts.pixel_type ?? 'half', opts.compression ?? 'rle');
      case 'bmp':
      case 'pgm':
      case 'ppm':
      case 'pnm':
        return encodeImageBytes(image, fmt);
    }
  }

  function imsave(
    fname: string | null | undefined,
    arr: NDArrayLike,
    options: ImsaveOptions | boolean = {},
  ): Uint8Array | void {
    const opts: ImsaveOptions = typeof options === 'boolean' ? { check_contrast: options } : (options ?? {});
    const checkContrast = opts.check_contrast ?? true;
    const nd = asNDArray(arr);

    if (checkContrast && nd.size > 0) {
      try {
        const isLow = withInputBuffer(mod, nd, (p, dt, sh) => Boolean(mod.io_gray_low_contrast(p, dt, sh)));
        if (isLow) {
          console.warn(`${typeof fname === 'string' ? fname : '<buffer>'} is a low contrast image`);
        }
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    let fmt: ImageFormat | undefined = opts.format;
    if (!fmt && typeof fname === 'string') {
      const match = /\.([a-z0-9]+)$/i.exec(fname);
      if (match) {
        fmt = SUPPORTED_EXT_MAP[match[1].toLowerCase()];
      }
    }
    if (!fmt) {
      fmt = nd.ndim === 3 && nd.shape[2] === 3 ? 'ppm' : nd.ndim === 3 && nd.shape[2] === 4 ? 'bmp' : 'pgm';
    }

    const bytes = imencode(fmt, nd, opts);
    if (fname === null || fname === undefined) {
      return bytes;
    }
    const fs = getNodeBuiltin<typeof import('node:fs')>('node:fs');
    if (fs && !fname.startsWith('mem://')) {
      fs.writeFileSync(fname, bytes);
    } else {
      virtualFiles.set(fname, bytes);
    }
  }

  function concatenate_images(ic: ImageCollection | readonly (NDArray | AnyTypedArray | any[])[]): NDArray {
    if (ic instanceof ImageCollection) {
      return ic.concatenate();
    }
    if (!Array.isArray(ic) || ic.length === 0) {
      throw new Error('Image dimensions must agree.');
    }
    const frames = ic.map((item) => asNDArray(item));
    const first = frames[0];
    const refDType: DTypeName = first.dtype;
    const refShape = first.shape;
    if (first.size === 0) {
      throw new Error('Cannot concatenate empty images');
    }
    for (let i = 1; i < frames.length; ++i) {
      const f = frames[i];
      if (f.dtype !== refDType || f.ndim !== refShape.length || f.shape.some((d, ax) => d !== refShape[ax])) {
        throw new Error('Image dimensions must agree.');
      }
    }

    const frameBytes = Math.max(1, first.data.byteLength);
    const totalBytes = frameBytes * frames.length;
    const blockPtr = mod._malloc(totalBytes);
    if (!blockPtr) {
      throw new Error(`WASM _malloc(${totalBytes}) failed`);
    }
    const ptrs: number[] = [];
    for (let i = 0; i < frames.length; ++i) {
      const p = blockPtr + i * frameBytes;
      const src = new Uint8Array(frames[i].data.buffer, frames[i].data.byteOffset, frames[i].data.byteLength);
      mod.HEAPU8.set(src, p);
      ptrs.push(p);
    }
    const ptrVec = toVecDouble(mod, ptrs);
    const shapeVec = toVecDouble(mod, refShape);
    try {
      return readOutputArray(mod, mod.io_concatenate_images(ptrVec, dtypeToCode(refDType), shapeVec));
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      ptrVec.delete();
      shapeVec.delete();
      mod._free(blockPtr);
    }
  }

  function expandLoadPattern(load_pattern: ImageSource | readonly ImageSource[]): ImageSource[] {
    if (Array.isArray(load_pattern)) {
      return [...load_pattern];
    }
    if (typeof load_pattern !== 'string') {
      return [load_pattern as ImageSource];
    }
    const sep = load_pattern.includes(';') ? ';' : ':';
    const rawParts = load_pattern.includes(';') || (load_pattern.includes(':') && !/^[a-zA-Z]:[\\/]/.test(load_pattern))
      ? load_pattern.split(sep).filter(Boolean)
      : [load_pattern];

    const expanded: string[] = [];
    const fs = getNodeBuiltin<typeof import('node:fs')>('node:fs');
    const pathMod = getNodeBuiltin<typeof import('node:path')>('node:path');

    for (const part of rawParts) {
      if (part.includes('*') || part.includes('?')) {
        let matched = false;
        for (const key of virtualFiles.keys()) {
          if (globMatch(part, key)) {
            expanded.push(key);
            matched = true;
          }
        }
        if (fs && pathMod) {
          const dir = pathMod.dirname(part);
          const basePat = pathMod.basename(part);
          if (fs.existsSync(dir)) {
            const entries = fs.readdirSync(dir).sort();
            for (const entry of entries) {
              if (globMatch(basePat, entry)) {
                expanded.push(pathMod.join(dir, entry));
                matched = true;
              }
            }
          }
        }
        if (!matched) {
          // Keep literal if nothing matched, consistent with explicit empty match
        }
      } else {
        expanded.push(part);
      }
    }
    return expanded;
  }

  class ImageCollection {
    #files: string[];
    #sources: ImageSource[];
    #conserve_memory: boolean;
    #load_func: (src: any, ...args: any[]) => NDArray;
    #load_func_kwargs: Record<string, any>;
    data: Array<NDArray | null>;

    constructor(
      load_pattern: ImageSource | readonly ImageSource[],
      conserve_memory = true,
      load_func: ((src: any, ...args: any[]) => NDArray) | null = null,
      load_func_kwargs: Record<string, any> = {},
    ) {
      this.#sources = expandLoadPattern(load_pattern);
      this.#files = this.#sources.map((s, idx) => (typeof s === 'string' ? s : `<buffer_${idx}>`));
      this.#conserve_memory = Boolean(conserve_memory);
      this.#load_func = load_func ?? ((src: any) => imread(src));
      this.#load_func_kwargs = load_func_kwargs;
      this.data = new Array<NDArray | null>(this.#sources.length).fill(null);
      if (!this.#conserve_memory) {
        for (let i = 0; i < this.#sources.length; ++i) {
          this.data[i] = this.#loadFrame(i);
        }
      }
    }

    get conserve_memory(): boolean {
      return this.#conserve_memory;
    }

    get files(): string[] {
      return [...this.#files];
    }

    get length(): number {
      return this.#sources.length;
    }

    len(): number {
      return this.#sources.length;
    }

    #loadFrame(idx: number): NDArray {
      const src = this.#sources[idx];
      if (src instanceof NDArray) return src;
      const loaded = Object.keys(this.#load_func_kwargs).length > 0
        ? this.#load_func(src, this.#load_func_kwargs)
        : this.#load_func(src);
      return asNDArray(loaded);
    }

    get(n: number): NDArray;
    get(start: number, stop?: number): ImageCollection;
    get(n: number, stop?: number): NDArray | ImageCollection {
      if (stop !== undefined) {
        const s = n < 0 ? Math.max(0, this.#sources.length + n) : Math.max(0, n);
        const e = stop < 0 ? Math.max(0, this.#sources.length + stop) : Math.min(this.#sources.length, stop);
        return new ImageCollection(this.#sources.slice(s, e), this.#conserve_memory, this.#load_func, this.#load_func_kwargs);
      }
      const idx = n < 0 ? this.#sources.length + n : n;
      if (idx < 0 || idx >= this.#sources.length) {
        throw new RangeError(`ImageCollection index ${n} out of range`);
      }
      if (!this.#conserve_memory && this.data[idx] !== null) {
        return this.data[idx]!;
      }
      const frame = this.#loadFrame(idx);
      if (!this.#conserve_memory) {
        this.data[idx] = frame;
      }
      return frame;
    }

    reload(n: number | null = null): void {
      if (n === null || n === undefined) {
        this.data.fill(null);
        if (!this.#conserve_memory) {
          for (let i = 0; i < this.#sources.length; ++i) {
            this.data[i] = this.#loadFrame(i);
          }
        }
      } else {
        const idx = n < 0 ? this.#sources.length + n : n;
        if (idx < 0 || idx >= this.#sources.length) {
          throw new RangeError(`ImageCollection index ${n} out of range`);
        }
        this.data[idx] = this.#conserve_memory ? null : this.#loadFrame(idx);
      }
    }

    concatenate(): NDArray {
      const frames: NDArray[] = [];
      for (let i = 0; i < this.#sources.length; ++i) {
        frames.push(this.get(i));
      }
      return concatenate_images(frames);
    }

    *[Symbol.iterator](): IterableIterator<NDArray> {
      for (let i = 0; i < this.#sources.length; ++i) {
        yield this.get(i);
      }
    }

    toString(): string {
      return `ImageCollection(${JSON.stringify(this.#files)})`;
    }
  }

  class MultiImage extends ImageCollection {
    #filename: string;

    constructor(
      filename: string | Uint8Array | ArrayBuffer,
      conserve_memory = true,
      dtype: DTypeName | null = null,
      imread_kwargs: Record<string, any> = {},
    ) {
      const loadFn = (src: any) => {
        const arr = imread(src, Boolean(imread_kwargs.as_gray));
        return dtype ? arr.astype(dtype) : arr;
      };
      super([filename], conserve_memory, loadFn, imread_kwargs);
      this.#filename = typeof filename === 'string' ? filename : '<buffer>';
    }

    get filename(): string {
      return this.#filename;
    }

    override toString(): string {
      return `MultiImage(${JSON.stringify(this.#filename)})`;
    }
  }

  function imread_collection(
    load_pattern: ImageSource | readonly ImageSource[],
    conserve_memory = true,
    _plugin?: any,
    plugin_args: Record<string, any> = {},
  ): ImageCollection {
    return new ImageCollection(load_pattern, conserve_memory, null, plugin_args);
  }

  function imread_collection_wrapper(imreadFn: (src: any, ...args: any[]) => NDArray) {
    return (load_pattern: ImageSource | readonly ImageSource[], conserve_memory = true): ImageCollection => {
      return new ImageCollection(load_pattern, conserve_memory, imreadFn);
    };
  }

  function loadFeatures(f: string | Uint8Array | ArrayBuffer, isSurf: boolean): SiftFeature[] | SurfFeature[] {
    let bytes: Uint8Array;
    if (typeof f === 'string' && f.includes('\n')) {
      bytes = new TextEncoder().encode(f);
    } else {
      bytes = readSourceBytes(f);
    }
    if (bytes.byteLength === 0) {
      throw new Error('Empty SIFT/SURF feature input');
    }
    const ptr = mod._malloc(bytes.byteLength);
    if (!ptr) {
      throw new Error(`WASM _malloc(${bytes.byteLength}) failed`);
    }
    let table: NDArray;
    try {
      mod.HEAPU8.set(bytes, ptr);
      table = readOutputArray(mod, mod.io_read_features(ptr, bytes.byteLength, isSurf));
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      mod._free(ptr);
    }

    const [count, stride] = table.shape;
    const vals = table.data as Float64Array;
    if (isSurf) {
      const out: SurfFeature[] = new Array(count);
      const descLen = stride - 6;
      for (let i = 0; i < count; ++i) {
        const off = i * stride;
        out[i] = {
          column: vals[off],
          row: vals[off + 1],
          second_moment: [vals[off + 2], vals[off + 3], vals[off + 4]],
          sign: vals[off + 5],
          data: vals.slice(off + 6, off + 6 + descLen),
        };
      }
      return out;
    } else {
      const out: SiftFeature[] = new Array(count);
      const descLen = stride - 4;
      for (let i = 0; i < count; ++i) {
        const off = i * stride;
        out[i] = {
          row: vals[off],
          column: vals[off + 1],
          scale: vals[off + 2],
          orientation: vals[off + 3],
          data: vals.slice(off + 4, off + 4 + descLen),
        };
      }
      return out;
    }
  }

  function load_sift(f: string | Uint8Array | ArrayBuffer): SiftFeature[] {
    return loadFeatures(f, false) as SiftFeature[];
  }

  function load_surf(f: string | Uint8Array | ArrayBuffer): SurfFeature[] {
    return loadFeatures(f, true) as SurfFeature[];
  }

  function push(img: NDArray | AnyTypedArray | Uint8ClampedArray | any[]): void {
    image_stack.push(asNDArray(img));
  }

  function pop(): NDArray {
    if (image_stack.length === 0) {
      throw new Error('pop from empty image stack');
    }
    return image_stack.pop()!;
  }

  return {
    ImageCollection,
    MultiImage,
    concatenate_images,
    decode_exr,
    decode_hdr,
    decode_jpeg,
    decode_png,
    decode_tiff,
    encode_exr,
    encode_hdr,
    encode_jpeg,
    encode_png,
    encode_tiff,
    imdecode,
    imencode,
    imread,
    imread_collection,
    imread_collection_wrapper,
    imsave,
    load_sift,
    load_surf,
    pop,
    push,
  };
}
