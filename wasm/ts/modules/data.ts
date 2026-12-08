import { createSeededRng, getNodeBuiltin } from '../helpers.js';
import {
  NDArray,
  readOutputArray,
  toVecDouble,
  translateWasmError,
} from '../ndarray.js';
import { SlimCVWasmModule } from '../types.js';

export interface DataModuleOptions {
  assetBaseUrl?: string;
}

export interface BinaryBlobsOptions {
  length?: number;
  blob_size_fraction?: number;
  n_dim?: number;
  volume_fraction?: number;
  rng?: number | (() => number) | null;
  boundary_mode?: 'nearest' | 'wrap';
}

export function createDataModule(mod: SlimCVWasmModule, _options: DataModuleOptions = {}) {
  function sha256Bytes(bytes: Uint8Array): string {
    const ptr = bytes.byteLength > 0 ? mod._malloc(bytes.byteLength) : 0;
    if (bytes.byteLength > 0 && !ptr) {
      throw new Error(`WASM _malloc(${bytes.byteLength}) failed`);
    }
    try {
      if (bytes.byteLength > 0) mod.HEAPU8.set(bytes, ptr);
      return mod.data_sha256_hex(ptr, bytes.byteLength);
    } finally {
      if (ptr) mod._free(ptr);
    }
  }

  function sha512Bytes(bytes: Uint8Array): string {
    const ptr = bytes.byteLength > 0 ? mod._malloc(bytes.byteLength) : 0;
    if (bytes.byteLength > 0 && !ptr) {
      throw new Error(`WASM _malloc(${bytes.byteLength}) failed`);
    }
    try {
      if (bytes.byteLength > 0) mod.HEAPU8.set(bytes, ptr);
      return mod.data_sha512_hex(ptr, bytes.byteLength);
    } finally {
      if (ptr) mod._free(ptr);
    }
  }

  function file_hash(fname: string | Uint8Array | ArrayBuffer, alg = 'sha256'): string {
    let bytes: Uint8Array;
    if (fname instanceof Uint8Array) {
      bytes = fname;
    } else if (fname instanceof ArrayBuffer) {
      bytes = new Uint8Array(fname);
    } else {
      const fs = getNodeBuiltin<typeof import('node:fs')>('node:fs');
      if (!fs) {
        throw new Error('file_hash(path) requires Node.js fs or a Uint8Array/ArrayBuffer in browser');
      }
      const buf = fs.readFileSync(fname);
      bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    const norm = alg.toLowerCase();
    if (norm === 'sha256') return sha256Bytes(bytes);
    if (norm === 'sha512') return sha512Bytes(bytes);

    const cryptoMod = getNodeBuiltin<typeof import('node:crypto')>('node:crypto');
    if (cryptoMod) {
      return cryptoMod.createHash(norm).update(bytes).digest('hex');
    }
    throw new Error(`Algorithm '${alg}' not available in this runtime (supported natively: sha256, sha512)`);
  }

  // Native C++ computed datasets
  function checkerboard(): NDArray {
    try {
      return readOutputArray(mod, mod.data_checkerboard());
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function shepp_logan_phantom(): NDArray {
    try {
      return readOutputArray(mod, mod.data_shepp_logan_phantom());
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function binary_blobs(
    lengthOrOptions: number | BinaryBlobsOptions = 512,
    blob_size_fraction = 0.1,
    n_dim = 2,
    volume_fraction = 0.5,
    rng: number | (() => number) | null = null,
    options?: { boundary_mode?: 'nearest' | 'wrap' },
  ): NDArray {
    let len = 512;
    let frac = blob_size_fraction;
    let ndim = n_dim;
    let volFrac = volume_fraction;
    let seed = rng;
    let boundaryMode: 'nearest' | 'wrap' = options?.boundary_mode ?? 'nearest';

    if (typeof lengthOrOptions === 'object' && lengthOrOptions !== null) {
      len = lengthOrOptions.length ?? 512;
      frac = lengthOrOptions.blob_size_fraction ?? 0.1;
      ndim = lengthOrOptions.n_dim ?? 2;
      volFrac = lengthOrOptions.volume_fraction ?? 0.5;
      seed = lengthOrOptions.rng ?? null;
      boundaryMode = lengthOrOptions.boundary_mode ?? 'nearest';
    } else {
      len = lengthOrOptions;
    }

    if (!Number.isInteger(len) || len < 1) {
      throw new Error('length must be a positive integer');
    }
    if (!Number.isInteger(ndim) || ndim < 1) {
      throw new Error('n_dim must be a positive integer');
    }
    if (!(frac > 0 && frac <= 1)) {
      throw new Error('blob_size_fraction must be in (0, 1]');
    }
    if (!(volFrac >= 0 && volFrac <= 1)) {
      throw new Error('volume_fraction must be in [0, 1]');
    }
    if (boundaryMode !== 'nearest' && boundaryMode !== 'wrap') {
      throw new Error(`Unsupported boundary_mode: ${boundaryMode}`);
    }

    const shape = Array.from({ length: ndim }, () => len);
    const total = shape.reduce((a, b) => a * b, 1);
    const nPoints = Math.pow(Math.trunc(1.0 / frac), ndim);
    const mask = new Float64Array(total);
    const rand = createSeededRng(seed);

    const strides = new Array<number>(ndim);
    let st = 1;
    for (let d = ndim - 1; d >= 0; --d) {
      strides[d] = st;
      st *= len;
    }
    const coords = new Int32Array(ndim * nPoints);
    for (let i = 0; i < coords.length; ++i) {
      coords[i] = Math.trunc(len * rand());
    }
    for (let p = 0; p < nPoints; ++p) {
      let off = 0;
      for (let d = 0; d < ndim; ++d) {
        const c = Math.min(len - 1, Math.max(0, coords[d * nPoints + p]));
        off += c * strides[d];
      }
      mask[off] = 1.0;
    }

    const sigma = 0.25 * len * frac;
    const ptr = mod._malloc(Math.max(1, mask.byteLength));
    if (!ptr) {
      throw new Error(`WASM _malloc(${mask.byteLength}) failed`);
    }
    const shVec = toVecDouble(mod, shape);
    try {
      mod.HEAPU8.set(new Uint8Array(mask.buffer), ptr);
      return readOutputArray(mod, mod.data_binary_blobs_field(ptr, shVec, sigma, boundaryMode, volFrac));
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      shVec.delete();
      mod._free(ptr);
    }
  }

  return {
    binary_blobs,
    checkerboard,
    file_hash,
    shepp_logan_phantom,
  };
}
