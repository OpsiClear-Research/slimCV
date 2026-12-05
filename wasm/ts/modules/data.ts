import { createSeededRng, getNodeBuiltin } from '../helpers.js';
import {
  NDArray,
  dtypeToCode,
  readOutputArray,
  toVecDouble,
  translateWasmError,
} from '../ndarray.js';
import { DTypeName, SlimCVWasmModule } from '../types.js';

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

export interface AssetSpec {
  name: string;
  files: string[];
  shape?: number[];
  dtype?: DTypeName;
  sha256?: string;
  bundledOffline: boolean;
}

export type RegisteredAssetSource =
  | NDArray
  | NDArray[]
  | Uint8Array
  | ArrayBuffer
  | { data: Uint8Array; shape: number[]; dtype: DTypeName; sha256?: string }
  | (() => Promise<NDArray | NDArray[] | Uint8Array> | NDArray | NDArray[] | Uint8Array);

const OFFLINE_ASSETS: Record<string, { file: string; shape: number[]; dtype: DTypeName; sha256: string }> = {
  brick: {
    file: 'brick.gray',
    shape: [512, 512],
    dtype: 'uint8',
    sha256: '664a145c5253f0d66db1a12776785f0ea35a44cc7447ffc933f6d6118dc58643',
  },
  camera: {
    file: 'camera.gray',
    shape: [512, 512],
    dtype: 'uint8',
    sha256: '5cb24482a53416f99052258be2b1ee38cd31c559a70c8a8b321cba231b332e21',
  },
  chelsea: {
    file: 'chelsea.rgb',
    shape: [300, 451, 3],
    dtype: 'uint8',
    sha256: '416b729128bfb2c3d1eb69bf9b1734a796293abc17939267b2dc94f8a5784031',
  },
  clock: {
    file: 'clock.gray',
    shape: [300, 400],
    dtype: 'uint8',
    sha256: 'ad313afa739ea86c00ce55d190f1fa284c1982e9bc70eb4c9b21ac29c5c7a85c',
  },
  coffee: {
    file: 'coffee.rgb',
    shape: [400, 600, 3],
    dtype: 'uint8',
    sha256: '0ce2b51640b9c95f19617f03eabf40c3f0368589cc1ee1190b70966165ac184f',
  },
  grass: {
    file: 'grass.gray',
    shape: [512, 512],
    dtype: 'uint8',
    sha256: 'b18dae4c68bf850a7a7b28a29d1846c76be890665117b57fd125fe29c4d4ede6',
  },
  gravel: {
    file: 'gravel.gray',
    shape: [512, 512],
    dtype: 'uint8',
    sha256: '3d51ad45f789cd8b98534b7af6bce774e499ead45421135afd757358c7230009',
  },
  horse: {
    file: 'horse.bool',
    shape: [328, 400],
    dtype: 'bool',
    sha256: '1c40c41499d11d4864907189c6d278bf0cb47e7dbf889ae1f5fb0359659a24ab',
  },
  text: {
    file: 'text.gray',
    shape: [172, 448],
    dtype: 'uint8',
    sha256: '6705caed21e6281799a52591c27498da5526cace39f2b6af3141b2ff11e2e517',
  },
};

const EXTERNAL_ASSET_FILES: Record<string, string[]> = {
  astronaut: ['astronaut.png'],
  brain: ['brain.tiff'],
  cell: ['cell.png'],
  cells3d: ['cells3d.tif'],
  coins: ['coins.png'],
  colorwheel: ['color.png'],
  eagle: ['eagle.png'],
  hubble_deep_field: ['hubble_deep_field.jpg'],
  human_mitosis: ['mitosis.tif'],
  immunohistochemistry: ['ihc.png'],
  kidney: ['kidney.tif'],
  lbp_frontal_face_cascade_filename: ['lbpcascade_frontalface_opencv.xml'],
  lfw_subset: ['lfw_subset.npy'],
  lily: ['lily.tif'],
  logo: ['logo.png'],
  microaneurysms: ['microaneurysms.png'],
  moon: ['moon.png'],
  nickel_solidification: ['solidification.tif'],
  page: ['page.png'],
  palisades_of_vogt: ['palisades_of_vogt.tif'],
  protein_transport: ['protein_transport.tif'],
  retina: ['retina.jpg'],
  rocket: ['rocket.jpg'],
  skin: ['skin.jpg'],
  stereo_motorcycle: ['motorcycle_left.png', 'motorcycle_right.png', 'motorcycle_disp.npz'],
  vortex: ['pivchallenge-B-B001_1.tif', 'pivchallenge-B-B001_2.tif'],
};

export function createDataModule(mod: SlimCVWasmModule, options: DataModuleOptions = {}) {
  let assetBaseUrl = options.assetBaseUrl ?? null;
  const customRegistry = new Map<string, RegisteredAssetSource>();
  const verifiedBytesCache = new Map<string, Uint8Array>();

  const ASSET_REGISTRY: Record<string, AssetSpec> = {};
  for (const [k, v] of Object.entries(OFFLINE_ASSETS)) {
    ASSET_REGISTRY[k] = {
      name: k,
      files: [v.file],
      shape: [...v.shape],
      dtype: v.dtype,
      sha256: v.sha256,
      bundledOffline: true,
    };
  }
  ASSET_REGISTRY.cat = { ...ASSET_REGISTRY.chelsea, name: 'cat' };
  for (const [k, files] of Object.entries(EXTERNAL_ASSET_FILES)) {
    ASSET_REGISTRY[k] = {
      name: k,
      files: [...files],
      bundledOffline: false,
    };
  }

  function setAssetBaseUrl(url: string | null): void {
    assetBaseUrl = url;
  }

  function registerAsset(name: string, source: RegisteredAssetSource): void {
    customRegistry.set(name, source);
  }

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

  function materializeRaw(bytes: Uint8Array, shape: readonly number[], dtype: DTypeName): NDArray {
    const ptr = bytes.byteLength > 0 ? mod._malloc(bytes.byteLength) : 0;
    if (bytes.byteLength > 0 && !ptr) {
      throw new Error(`WASM _malloc(${bytes.byteLength}) failed`);
    }
    const shVec = toVecDouble(mod, shape);
    try {
      if (bytes.byteLength > 0) mod.HEAPU8.set(bytes, ptr);
      return readOutputArray(mod, mod.data_materialize_asset(ptr, bytes.byteLength, dtypeToCode(dtype), shVec));
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      shVec.delete();
      if (ptr) mod._free(ptr);
    }
  }

  function decodeEncodedBytes(bytes: Uint8Array): NDArray | null {
    const ptr = bytes.byteLength > 0 ? mod._malloc(bytes.byteLength) : 0;
    if (!ptr) return null;
    try {
      mod.HEAPU8.set(bytes, ptr);
      if (bytes.length >= 2 && bytes[0] === 0x42 && bytes[1] === 0x4d) {
        return readOutputArray(mod, mod.io_decode_bmp(ptr, bytes.byteLength));
      }
      if (
        bytes.length >= 2 &&
        bytes[0] === 0x50 &&
        (bytes[1] === 0x32 || bytes[1] === 0x33 || bytes[1] === 0x35 || bytes[1] === 0x36)
      ) {
        return readOutputArray(mod, mod.io_decode_netpbm(ptr, bytes.byteLength, 64 * 1024 * 1024));
      }
      return null;
    } finally {
      mod._free(ptr);
    }
  }

  function candidateAssetUrls(filename: string): string[] {
    const urls: string[] = [];
    if (assetBaseUrl) {
      const base = assetBaseUrl.endsWith('/') ? assetBaseUrl : `${assetBaseUrl}/`;
      urls.push(new URL(filename, base).href);
    }
    try {
      urls.push(new URL(`./assets/${filename}`, import.meta.url).href);
      urls.push(new URL(`../assets/${filename}`, import.meta.url).href);
      urls.push(new URL(`../../../python/slimcv/_data_assets/${filename}`, import.meta.url).href);
      urls.push(new URL(`../../python/slimcv/_data_assets/${filename}`, import.meta.url).href);
    } catch {
      // Fallback if import.meta.url is non-hierarchical
      urls.push(`./assets/${filename}`);
    }
    return urls;
  }

  async function fetchAssetBytes(filename: string): Promise<Uint8Array> {
    const cached = verifiedBytesCache.get(filename);
    if (cached) return cached;

    const fsPromises = getNodeBuiltin<typeof import('node:fs/promises')>('node:fs/promises');
    const urlMod = getNodeBuiltin<typeof import('node:url')>('node:url');
    const candidates = candidateAssetUrls(filename);
    const errors: string[] = [];

    for (const candidate of candidates) {
      try {
        if (fsPromises && urlMod && candidate.startsWith('file:')) {
          const fsPath = urlMod.fileURLToPath(candidate);
          const buf = await fsPromises.readFile(fsPath);
          return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
        }
        if (typeof fetch === 'function') {
          const res = await fetch(candidate);
          if (res.ok) {
            return new Uint8Array(await res.arrayBuffer());
          }
          errors.push(`${candidate} -> HTTP ${res.status}`);
        }
      } catch (err: any) {
        errors.push(`${candidate} -> ${err?.message ?? String(err)}`);
      }
    }

    throw new Error(
      `Unable to load dataset asset '${filename}'. Checked:\n${errors.join('\n')}\n` +
      `Configure { assetBaseUrl } in createDataModule(mod, { assetBaseUrl }) or call registerAsset().`,
    );
  }

  async function loadRawAsset(
    filename: string,
    shape: readonly number[],
    dtype: DTypeName,
    expectedSha256?: string,
  ): Promise<NDArray> {
    const bytes = await fetchAssetBytes(filename);
    const expectedElements = shape.reduce((a, b) => a * b, 1);
    const itemBytes = dtype === 'bool' || dtype === 'uint8' || dtype === 'int8' ? 1
      : dtype === 'uint16' || dtype === 'int16' ? 2
      : dtype === 'uint32' || dtype === 'int32' || dtype === 'float32' ? 4 : 8;
    if (bytes.byteLength !== expectedElements * itemBytes) {
      throw new Error(`Asset '${filename}' size ${bytes.byteLength} does not match expected ${expectedElements * itemBytes}`);
    }
    if (expectedSha256) {
      const actual = sha256Bytes(bytes);
      if (actual !== expectedSha256) {
        throw new Error(`SHA-256 mismatch for '${filename}': expected ${expectedSha256}, got ${actual}`);
      }
    }
    verifiedBytesCache.set(filename, bytes);
    return materializeRaw(bytes, shape, dtype);
  }

  async function loadOfflineSample(key: keyof typeof OFFLINE_ASSETS): Promise<NDArray> {
    const reg = customRegistry.get(key);
    if (reg) {
      return resolveCustomAsset(reg);
    }
    const spec = OFFLINE_ASSETS[key];
    return loadRawAsset(spec.file, spec.shape, spec.dtype, spec.sha256);
  }

  async function resolveCustomAsset(src: RegisteredAssetSource): Promise<NDArray> {
    const val = typeof src === 'function' ? await src() : src;
    if (val instanceof NDArray) return val.copy();
    if (val instanceof Uint8Array || val instanceof ArrayBuffer) {
      const bytes = val instanceof Uint8Array ? val : new Uint8Array(val);
      const decoded = decodeEncodedBytes(bytes);
      if (decoded) return decoded;
      throw new Error('Cannot decode raw Uint8Array without shape/dtype metadata; pass { data, shape, dtype }');
    }
    if (typeof val === 'object' && val !== null && 'data' in val) {
      if (val.sha256) {
        const digest = sha256Bytes(val.data);
        if (digest !== val.sha256) {
          throw new Error(`SHA-256 mismatch for registered asset: expected ${val.sha256}, got ${digest}`);
        }
      }
      return materializeRaw(val.data, val.shape, val.dtype);
    }
    throw new Error('Unsupported registered asset source');
  }

  async function loadExternalSample(name: string): Promise<NDArray> {
    const reg = customRegistry.get(name);
    if (reg) {
      return resolveCustomAsset(reg);
    }
    const files = EXTERNAL_ASSET_FILES[name];
    if (!files || files.length === 0) {
      throw new Error(`Unknown dataset '${name}'`);
    }
    const primary = files[0];
    const stem = primary.replace(/\.[^.]+$/, '');
    const candidates = [primary, `${stem}.ppm`, `${stem}.pgm`, `${stem}.bmp`];
    for (const fname of candidates) {
      try {
        const bytes = await fetchAssetBytes(fname);
        const decoded = decodeEncodedBytes(bytes);
        if (decoded) return decoded;
      } catch {
        // try next
      }
    }
    throw new Error(
      `Dataset '${name}' (${files.join(', ')}) is not bundled offline in @slimcv/wasm. ` +
      `Provide decoded PGM/PPM/BMP assets via createDataModule(mod, { assetBaseUrl }) or call registerAsset('${name}', ...).`,
    );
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

  // Offline bundled raw asset loaders (9 binary files -> 10 APIs including cat alias)
  const brick = () => loadOfflineSample('brick');
  const camera = () => loadOfflineSample('camera');
  const chelsea = () => loadOfflineSample('chelsea');
  const cat = chelsea;
  const clock = () => loadOfflineSample('clock');
  const coffee = () => loadOfflineSample('coffee');
  const grass = () => loadOfflineSample('grass');
  const gravel = () => loadOfflineSample('gravel');
  const horse = () => loadOfflineSample('horse');
  const text = () => loadOfflineSample('text');

  // Configurable external dataset loaders (27 APIs)
  const astronaut = () => loadExternalSample('astronaut');
  const brain = () => loadExternalSample('brain');
  const cell = () => loadExternalSample('cell');
  const cells3d = () => loadExternalSample('cells3d');
  const coins = () => loadExternalSample('coins');
  const colorwheel = () => loadExternalSample('colorwheel');
  const eagle = () => loadExternalSample('eagle');
  const hubble_deep_field = () => loadExternalSample('hubble_deep_field');
  const human_mitosis = () => loadExternalSample('human_mitosis');
  const immunohistochemistry = () => loadExternalSample('immunohistochemistry');
  const kidney = () => loadExternalSample('kidney');
  const lfw_subset = () => loadExternalSample('lfw_subset');
  const lily = () => loadExternalSample('lily');
  const logo = () => loadExternalSample('logo');
  const microaneurysms = () => loadExternalSample('microaneurysms');
  const moon = () => loadExternalSample('moon');
  const nickel_solidification = () => loadExternalSample('nickel_solidification');
  const page = () => loadExternalSample('page');
  const palisades_of_vogt = () => loadExternalSample('palisades_of_vogt');
  const protein_transport = () => loadExternalSample('protein_transport');
  const retina = () => loadExternalSample('retina');
  const rocket = () => loadExternalSample('rocket');
  const skin = () => loadExternalSample('skin');

  async function lbp_frontal_face_cascade_filename(): Promise<string> {
    const fname = 'lbpcascade_frontalface_opencv.xml';
    const fsPromises = getNodeBuiltin<typeof import('node:fs/promises')>('node:fs/promises');
    const urlMod = getNodeBuiltin<typeof import('node:url')>('node:url');
    for (const candidate of candidateAssetUrls(fname)) {
      if (fsPromises && urlMod && candidate.startsWith('file:')) {
        const p = urlMod.fileURLToPath(candidate);
        try {
          await fsPromises.access(p);
          return p;
        } catch {
          // continue
        }
      }
    }
    return candidateAssetUrls(fname)[0];
  }

  async function stereo_motorcycle(): Promise<[NDArray, NDArray, NDArray]> {
    const reg = customRegistry.get('stereo_motorcycle');
    if (typeof reg === 'function') {
      const val = await reg();
      if (Array.isArray(val) && val.length === 3) {
        return val as [NDArray, NDArray, NDArray];
      }
    }
    const left = await loadExternalSample('stereo_motorcycle_left').catch(() => loadExternalSample('stereo_motorcycle'));
    const right = await loadExternalSample('stereo_motorcycle_right');
    const disp = await loadExternalSample('stereo_motorcycle_disp');
    return [left, right, disp];
  }

  async function vortex(): Promise<[NDArray, NDArray]> {
    const reg = customRegistry.get('vortex');
    if (typeof reg === 'function') {
      const val = await reg();
      if (Array.isArray(val) && val.length === 2) {
        return val as [NDArray, NDArray];
      }
    }
    const im0 = await loadExternalSample('vortex');
    const im1 = await loadExternalSample('vortex_2');
    return [im0, im1];
  }

  async function download_all(directory: string | null = null): Promise<string[]> {
    if (directory) {
      setAssetBaseUrl(directory);
    }
    const loaded: string[] = [];
    for (const name of Object.keys(OFFLINE_ASSETS)) {
      try {
        await loadOfflineSample(name as keyof typeof OFFLINE_ASSETS);
        loaded.push(name);
      } catch {
        // Skip unavailable assets
      }
    }
    for (const name of Object.keys(EXTERNAL_ASSET_FILES)) {
      if (customRegistry.has(name)) {
        try {
          await loadExternalSample(name);
          loaded.push(name);
        } catch {
          // Skip unavailable assets
        }
      }
    }
    return loaded;
  }

  return {
    astronaut,
    binary_blobs,
    brain,
    brick,
    camera,
    cat,
    cell,
    cells3d,
    checkerboard,
    chelsea,
    clock,
    coffee,
    coins,
    colorwheel,
    download_all,
    eagle,
    file_hash,
    grass,
    gravel,
    horse,
    hubble_deep_field,
    human_mitosis,
    immunohistochemistry,
    kidney,
    lbp_frontal_face_cascade_filename,
    lfw_subset,
    lily,
    logo,
    microaneurysms,
    moon,
    nickel_solidification,
    page,
    palisades_of_vogt,
    protein_transport,
    retina,
    rocket,
    shepp_logan_phantom,
    skin,
    stereo_motorcycle,
    text,
    vortex,
    // Helper utilities for asset configuration/offline buffer loading
    ASSET_REGISTRY,
    loadRawAsset,
    registerAsset,
    setAssetBaseUrl,
  };
}
