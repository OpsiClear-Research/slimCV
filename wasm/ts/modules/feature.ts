import { isOptionsObject } from '../helpers.js';
import {
  NDArray,
  asNDArray,
  readOutputArray,
  readOutputArrayList,
  toVecDouble,
  toVecInt,
  toVecString,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
  withWasmInput,
} from '../ndarray.js';
import { AnyTypedArray, BorderMode, SlimCVWasmModule } from '../types.js';

export type ArrayLikeInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

class SeededRng {
  private state: number;
  private hasSpare = false;
  private spare = 0;

  constructor(seed = 1) {
    this.state = (Math.trunc(seed) >>> 0) || 1;
  }

  nextU32(): number {
    // Mulberry32
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  }

  random(): number {
    return this.nextU32() / 4294967296;
  }

  standardNormal(): number {
    if (this.hasSpare) {
      this.hasSpare = false;
      return this.spare;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = this.random();
    while (v === 0) v = this.random();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    this.spare = mag * Math.sin(2.0 * Math.PI * v);
    this.hasSpare = true;
    return mag * Math.cos(2.0 * Math.PI * v);
  }

  integers(low: number, high: number): number {
    return low + Math.floor(this.random() * (high - low));
  }

  clone(): SeededRng {
    const r = new SeededRng(1);
    r.state = this.state;
    r.hasSpare = this.hasSpare;
    r.spare = this.spare;
    return r;
  }
}

function gaussianWeights(sigma: number, radius: number): number[] {
  const variance = sigma * sigma;
  const len = 2 * radius + 1;
  const phi = new Array<number>(len);
  let sum = 0;
  for (let i = 0; i < len; ++i) {
    const x = i - radius;
    const v = Math.exp((-0.5 / variance) * x * x);
    phi[i] = v;
    sum += v;
  }
  const out = new Array<number>(len);
  for (let i = 0; i < len; ++i) {
    out[i] = phi[len - 1 - i] / sum;
  }
  return out;
}

const LBP_METHODS: Record<string, number> = {
  default: 0,
  ror: 1,
  uniform: 2,
  nri_uniform: 3,
  var: 4,
};

const HOG_NORMS: Record<string, number> = {
  L1: 0,
  'L1-sqrt': 1,
  L2: 2,
  'L2-Hys': 3,
};

const DAISY_NORMS: Record<string, number> = {
  off: 0,
  l1: 1,
  l2: 2,
  daisy: 3,
};

const HAAR_FAMILIES = ['type-2-x', 'type-2-y', 'type-3-x', 'type-3-y', 'type-4'] as const;
const HAAR_TILES: ReadonlyArray<[number, number]> = [
  [2, 1],
  [1, 2],
  [3, 1],
  [1, 3],
  [2, 2],
];

export interface CascadeDetectionBox {
  r: number;
  c: number;
  width: number;
  height: number;
}

export interface DiagonalGMM {
  n_components: number;
  covariance_type: 'diag';
  weights_: NDArray;
  means_: NDArray;
  covariances_: NDArray;
  precisions_cholesky_: NDArray;
  converged_: boolean;
  n_iter_: number;
  lower_bound_: number;
}

export function createFeatureModule(mod: SlimCVWasmModule) {
  // -------------------------------------------------------------------------
  // Class 1: BRIEF
  // -------------------------------------------------------------------------
  class BRIEF {
    descriptor_size: number;
    patch_size: number;
    mode: string;
    sigma: number;
    rng: SeededRng;
    descriptors: NDArray | null = null;
    mask: NDArray | null = null;

    constructor(
      descriptor_size: number | { descriptor_size?: number; patch_size?: number; mode?: string; sigma?: number; rng?: number | SeededRng } = 256,
      patch_size = 49,
      mode = 'normal',
      sigma = 1,
      rng: number | SeededRng = 1,
    ) {
      if (isOptionsObject(descriptor_size)) {
        const opts = descriptor_size;
        descriptor_size = opts.descriptor_size ?? 256;
        patch_size = opts.patch_size ?? 49;
        mode = opts.mode ?? 'normal';
        sigma = opts.sigma ?? 1;
        rng = opts.rng ?? 1;
      }
      const m = mode.toLowerCase();
      if (m !== 'normal' && m !== 'uniform') {
        throw new Error("`mode` must be 'normal' or 'uniform'.");
      }
      this.descriptor_size = descriptor_size;
      this.patch_size = patch_size;
      this.mode = m;
      this.sigma = sigma;
      this.rng = rng instanceof SeededRng ? rng.clone() : new SeededRng(Number(rng));
    }

    extract(image: ArrayLikeInput, keypoints: ArrayLikeInput): void {
      const imgArr = asNDArray(image);
      if (imgArr.size === 0) throw new Error('The parameter `image` cannot be an empty array');
      if (imgArr.ndim !== 2) throw new Error('The parameter `image` must be a 2-dimensional array');
      const kpArr = asNDArray(keypoints);
      if (kpArr.ndim !== 2 || kpArr.shape[1] !== 2) {
        throw new Error('keypoints must have shape (N, 2)');
      }

      const rng = this.rng.clone();
      const width = this.descriptor_size;
      const patch = this.patch_size;
      const distance = Math.floor(patch / 2);
      const low = Math.floor(-(patch - 2) / 2);

      const firstBuf = new Int32Array(width * 2);
      const secondBuf = new Int32Array(width * 2);
      if (this.mode === 'normal') {
        const filtered: number[] = [];
        let guard = 0;
        while (filtered.length < 4 * width && guard < width * 64) {
          const val = Math.trunc((patch / 5.0) * rng.standardNormal());
          if (val < distance && val > low) filtered.push(val);
          ++guard;
        }
        if (filtered.length < 4 * width) {
          throw new Error('Failed to sample sufficient BRIEF pairs');
        }
        for (let i = 0; i < 2 * width; ++i) firstBuf[i] = filtered[i];
        for (let i = 0; i < 2 * width; ++i) secondBuf[i] = filtered[2 * width + i];
      } else {
        for (let i = 0; i < 2 * width; ++i) firstBuf[i] = rng.integers(low, distance + 1);
        for (let i = 0; i < 2 * width; ++i) secondBuf[i] = rng.integers(low, distance + 1);
      }

      const [rows, cols] = imgArr.shape;
      const nKp = kpArr.shape[0];
      const kpRaw = kpArr.data as any;
      const maskBuf = new Uint8Array(nKp);
      const selectedList: number[] = [];
      for (let i = 0; i < nKp; ++i) {
        const r = Number(kpRaw[2 * i]);
        const c = Number(kpRaw[2 * i + 1]);
        const ok = distance - 1 < r && r < rows - distance + 1 && distance - 1 < c && c < cols - distance + 1;
        maskBuf[i] = ok ? 1 : 0;
        if (ok) {
          selectedList.push(Math.trunc(r), Math.trunc(c));
        }
      }
      this.mask = new NDArray(maskBuf, [nKp], 'bool');

      const selectedNd = new NDArray(Int32Array.from(selectedList), [selectedList.length / 2, 2], 'int32');
      const firstNd = new NDArray(firstBuf, [width, 2], 'int32');
      const secondNd = new NDArray(secondBuf, [width, 2], 'int32');

      try {
        this.descriptors = withInputBuffer(mod, imgArr, (iPtr, iDt, iSh) =>
          withInputBuffer(mod, selectedNd, (kPtr, kDt, kSh) =>
            withInputBuffer(mod, firstNd, (fPtr, fDt, fSh) =>
              withInputBuffer(mod, secondNd, (sPtr, sDt, sSh) =>
                readOutputArray(
                  mod,
                  mod.feature_brief_extract(iPtr, iDt, iSh, kPtr, kDt, kSh, fPtr, fDt, fSh, sPtr, sDt, sSh, this.sigma),
                ),
              ),
            ),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Class 2: CENSURE
  // -------------------------------------------------------------------------
  class CENSURE {
    min_scale: number;
    max_scale: number;
    mode: string;
    non_max_threshold: number;
    line_threshold: number;
    keypoints: NDArray | null = null;
    scales: NDArray | null = null;

    constructor(
      min_scale: number | { min_scale?: number; max_scale?: number; mode?: string; non_max_threshold?: number; line_threshold?: number } = 1,
      max_scale = 7,
      mode = 'DoB',
      non_max_threshold = 0.15,
      line_threshold = 10,
    ) {
      if (isOptionsObject(min_scale)) {
        const opts = min_scale;
        min_scale = opts.min_scale ?? 1;
        max_scale = opts.max_scale ?? 7;
        mode = opts.mode ?? 'DoB';
        non_max_threshold = opts.non_max_threshold ?? 0.15;
        line_threshold = opts.line_threshold ?? 10;
      }
      const m = mode.toLowerCase();
      if (m !== 'dob' && m !== 'octagon' && m !== 'star') {
        throw new Error("`mode` must be one of 'DoB', 'Octagon', 'STAR'.");
      }
      if (min_scale < 1 || max_scale < 1 || max_scale - min_scale < 2) {
        throw new Error('The scales must be >= 1 and the number of scales should be >= 3.');
      }
      this.min_scale = min_scale;
      this.max_scale = max_scale;
      this.mode = m;
      this.non_max_threshold = non_max_threshold;
      this.line_threshold = line_threshold;
    }

    detect(image: ArrayLikeInput): void {
      const arr = asNDArray(image);
      if (arr.size === 0) throw new Error('The parameter `image` cannot be an empty array');
      if (arr.ndim !== 2 || Math.min(...arr.shape) <= 1) {
        throw new Error('The parameter `image` must be a 2-dimensional array');
      }
      if (this.mode === 'dob' && Math.min(...arr.shape) <= 4 * this.max_scale) {
        throw new Error('CENSURE DoB image is too small for max_scale');
      }
      const modeMap: Record<string, number> = { dob: 0, octagon: 1, star: 2 };
      try {
        const res = withInputBuffer(mod, arr, (ptr, dt, sh) =>
          mod.feature_censure_detect(
            ptr,
            dt,
            sh,
            this.min_scale | 0,
            this.max_scale | 0,
            modeMap[this.mode],
            this.non_max_threshold,
            this.line_threshold,
          ),
        );
        this.keypoints = readOutputArray(mod, res.keypoints);
        this.scales = readOutputArray(mod, res.scales);
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Class 3: Cascade
  // -------------------------------------------------------------------------
  class Cascade {
    _model: any;

    constructor(xml_file: string | Uint8Array | ArrayBuffer | { read(): string | Uint8Array }, eps = 1e-5) {
      let xmlStr: string;
      if (typeof xml_file === 'string') {
        const trimmed = xml_file.trimStart();
        if (trimmed.startsWith('<')) {
          xmlStr = xml_file;
        } else if (mod.FS && typeof mod.FS.readFile === 'function') {
          xmlStr = mod.FS.readFile(xml_file, { encoding: 'utf8' });
        } else {
          throw new Error(`Cascade requires an XML string, Uint8Array, or Emscripten VFS path; got '${xml_file}'`);
        }
      } else if (xml_file instanceof Uint8Array) {
        xmlStr = new TextDecoder('utf-8').decode(xml_file);
      } else if (xml_file instanceof ArrayBuffer) {
        xmlStr = new TextDecoder('utf-8').decode(new Uint8Array(xml_file));
      } else if (xml_file && typeof xml_file.read === 'function') {
        const content = xml_file.read();
        xmlStr = typeof content === 'string' ? content : new TextDecoder('utf-8').decode(content);
      } else {
        throw new Error('Invalid xml_file argument for Cascade');
      }
      try {
        this._model = new mod.feature_Cascade(xmlStr, eps);
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    get eps(): number { return this._model.eps; }
    set eps(v: number) { this._model.eps = v; }
    get window_height(): number { return this._model.window_height; }
    get window_width(): number { return this._model.window_width; }
    get stages_number(): number { return this._model.stages_number; }
    get stumps_number(): number { return this._model.stumps_number; }
    get features_number(): number { return this._model.features_number; }

    delete(): void {
      if (this._model) {
        this._model.delete();
        this._model = null;
      }
    }

    _get_valid_scale_factors(min_size: readonly [number, number], max_size: readonly [number, number], scale_step: number): number[] {
      const h = this.window_height;
      const w = this.window_width;
      const logStep = Math.log(scale_step);
      const high = Math.min(Math.log(max_size[0] / h) / logStep, Math.log(max_size[1] / w) / logStep);
      const low = Math.max(Math.log(min_size[0] / h) / logStep, Math.log(min_size[1] / w) / logStep, 0);
      const scales: number[] = [];
      for (let s = low; s < high; s += 1.0) {
        scales.push(Math.fround(Math.pow(scale_step, s)));
      }
      return scales;
    }

    detect_multi_scale(
      img: ArrayLikeInput,
      scale_factor: number,
      step_ratio: number,
      min_size: readonly [number, number],
      max_size: readonly [number, number],
      min_neighbor_number = 4,
      intersection_score_threshold = 0.5,
    ): CascadeDetectionBox[] {
      const arr = asNDArray(img);
      if (arr.ndim !== 2 && arr.ndim !== 3) {
        throw new Error(`Buffer has wrong number of dimensions (expected 2 or 3, got ${arr.ndim})`);
      }
      const scales = this._get_valid_scale_factors(min_size, max_size, scale_factor);
      const scalesVec = toVecDouble(mod, scales);
      try {
        const boxesVec = withInputBuffer(mod, arr, (ptr, dt, sh) =>
          this._model.detect(ptr, dt, sh, scalesVec, step_ratio, min_neighbor_number | 0, intersection_score_threshold),
        );
        const out: CascadeDetectionBox[] = [];
        try {
          const n = boxesVec.size();
          for (let i = 0; i < n; ++i) {
            const b = boxesVec.get(i);
            out.push({ r: b.r, c: b.c, width: b.width, height: b.height });
          }
        } finally {
          boxesVec.delete();
        }
        return out;
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        scalesVec.delete();
      }
    }
  }

  // -------------------------------------------------------------------------
  // Class 4: ORB
  // -------------------------------------------------------------------------
  class ORB {
    downscale: number;
    n_scales: number;
    n_keypoints: number;
    fast_n: number;
    fast_threshold: number;
    harris_k: number;
    keypoints: NDArray | null = null;
    scales: NDArray | null = null;
    responses: NDArray | null = null;
    orientations: NDArray | null = null;
    descriptors: NDArray | null = null;
    mask_: NDArray | null = null;

    constructor(
      downscale: number | { downscale?: number; n_scales?: number; n_keypoints?: number; fast_n?: number; fast_threshold?: number; harris_k?: number } = 1.2,
      n_scales = 8,
      n_keypoints = 500,
      fast_n = 9,
      fast_threshold = 0.08,
      harris_k = 0.04,
    ) {
      if (isOptionsObject(downscale)) {
        const opts = downscale;
        downscale = opts.downscale ?? 1.2;
        n_scales = opts.n_scales ?? 8;
        n_keypoints = opts.n_keypoints ?? 500;
        fast_n = opts.fast_n ?? 9;
        fast_threshold = opts.fast_threshold ?? 0.08;
        harris_k = opts.harris_k ?? 0.04;
      }
      this.downscale = downscale;
      this.n_scales = n_scales;
      this.n_keypoints = n_keypoints;
      this.fast_n = fast_n;
      this.fast_threshold = fast_threshold;
      this.harris_k = harris_k;
    }

    _build_pyramid(image: ArrayLikeInput): NDArray[] {
      const arr = asNDArray(image);
      if (arr.size === 0) throw new Error('The parameter `image` cannot be an empty array');
      if (arr.ndim !== 2 || Math.min(...arr.shape) <= 1) {
        throw new Error('The parameter `image` must be a 2-dimensional array');
      }
      if (this.downscale <= 1) throw new Error('scale factor must be greater than 1');

      let current = withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(mod, mod.feature_orb_prepare(ptr, dt, sh)),
      );
      const pyramid: NDArray[] = [current];
      const sigma = (2 * this.downscale) / 6.0;
      const weights = gaussianWeights(sigma, Math.trunc(4 * sigma + 0.5));
      const weightsVec = toVecDouble(mod, weights);
      try {
        let octave = 0;
        while (octave < this.n_scales - 1) {
          ++octave;
          const r = Math.ceil(current.shape[0] / this.downscale);
          const c = Math.ceil(current.shape[1] / this.downscale);
          if (r === current.shape[0] && c === current.shape[1]) break;
          current = withInputBuffer(mod, current, (ptr, dt, sh) =>
            readOutputArray(mod, mod.feature_orb_reduce(ptr, dt, sh, r, c, weightsVec, false)),
          );
          pyramid.push(current);
        }
      } finally {
        weightsVec.delete();
      }
      return pyramid;
    }

    _detect_octave(octave_image: NDArray): [NDArray, NDArray, NDArray] {
      const res = withInputBuffer(mod, octave_image, (ptr, dt, sh) =>
        mod.feature_orb_detect_octave(ptr, dt, sh, this.fast_n | 0, this.fast_threshold, this.harris_k),
      );
      return [
        readOutputArray(mod, res.points),
        readOutputArray(mod, res.orientations),
        readOutputArray(mod, res.responses),
      ];
    }

    _extract_octave(octave_image: NDArray, keypoints: NDArray, orientations: NDArray): [NDArray, NDArray] {
      const res = withInputBuffer(mod, octave_image, (iPtr, iDt, iSh) =>
        withInputBuffer(mod, keypoints, (pPtr, pDt, pSh) =>
          withInputBuffer(mod, orientations, (oPtr, oDt, oSh) =>
            mod.feature_orb_extract_octave(iPtr, iDt, iSh, pPtr, pDt, pSh, oPtr, oDt, oSh),
          ),
        ),
      );
      return [readOutputArray(mod, res.descriptors), readOutputArray(mod, res.mask)];
    }

    _runDetect(image: ArrayLikeInput, describe: boolean): void {
      try {
        const pyramid = this._build_pyramid(image);
        const kpList: number[] = [];
        const oriList: number[] = [];
        const respList: number[] = [];
        const scaleList: number[] = [];
        const descList: Uint8Array[] = [];

        for (let octave = 0; octave < pyramid.length; ++octave) {
          const level = pyramid[octave];
          if (Math.min(...level.shape) <= 1) break;
          const [pts, angles, scores] = this._detect_octave(level);
          const scale = Math.pow(this.downscale, octave);
          const nPts = pts.shape[0];
          const pData = pts.data as any;
          const aData = angles.data as any;
          const sData = scores.data as any;

          if (describe) {
            if (nPts === 0) continue;
            const [bits, mask] = this._extract_octave(level, pts, angles);
            const mData = mask.data as Uint8Array;
            const bData = bits.data as Uint8Array;
            let keptIdx = 0;
            for (let i = 0; i < nPts; ++i) {
              if (mData[i]) {
                kpList.push(Number(pData[2 * i]) * scale, Number(pData[2 * i + 1]) * scale);
                oriList.push(Number(aData[i]));
                respList.push(Number(sData[i]));
                scaleList.push(scale);
                descList.push(bData.subarray(keptIdx * 256, (keptIdx + 1) * 256));
                ++keptIdx;
              }
            }
          } else {
            for (let i = 0; i < nPts; ++i) {
              kpList.push(Number(pData[2 * i]) * scale, Number(pData[2 * i + 1]) * scale);
              oriList.push(Number(aData[i]));
              respList.push(Number(sData[i]));
              scaleList.push(scale);
            }
          }
        }

        const total = respList.length;
        if (describe && total === 0) {
          throw new Error(
            'ORB found no features. Try passing in an image containing greater intensity contrasts between adjacent pixels.',
          );
        }

        let order = Array.from({ length: total }, (_, i) => i);
        if (total >= this.n_keypoints) {
          order.sort((a, b) => respList[b] - respList[a]);
          order = order.slice(0, this.n_keypoints);
        }

        const outN = order.length;
        const kpBuf = new Float64Array(outN * 2);
        const oriBuf = new Float64Array(outN);
        const respBuf = new Float64Array(outN);
        const sclBuf = new Float64Array(outN);
        const descBuf = describe ? new Uint8Array(outN * 256) : null;

        for (let idx = 0; idx < outN; ++idx) {
          const src = order[idx];
          kpBuf[2 * idx] = kpList[2 * src];
          kpBuf[2 * idx + 1] = kpList[2 * src + 1];
          oriBuf[idx] = oriList[src];
          respBuf[idx] = respList[src];
          sclBuf[idx] = scaleList[src];
          if (descBuf) descBuf.set(descList[src], idx * 256);
        }

        this.keypoints = new NDArray(kpBuf, [outN, 2], 'float64');
        this.orientations = new NDArray(oriBuf, [outN], 'float64');
        this.responses = new NDArray(respBuf, [outN], 'float64');
        this.scales = new NDArray(sclBuf, [outN], 'float64');
        if (descBuf) {
          this.descriptors = new NDArray(descBuf, [outN, 256], 'bool');
        }
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    detect(image: ArrayLikeInput): void {
      this._runDetect(image, false);
    }

    extract(image: ArrayLikeInput, keypoints: ArrayLikeInput, scales: ArrayLikeInput, orientations: ArrayLikeInput): void {
      const pyramid = this._build_pyramid(image);
      const kpArr = asNDArray(keypoints).astype('float64');
      const sclArr = asNDArray(scales).astype('float64');
      const oriArr = asNDArray(orientations).astype(pyramid[0].dtype);
      const n = kpArr.shape[0];
      const kpData = kpArr.data as Float64Array;
      const sclData = sclArr.data as Float64Array;
      const oriData = oriArr.data as any;

      const octaves = new Int32Array(n);
      const logDown = Math.log(this.downscale);
      for (let i = 0; i < n; ++i) {
        octaves[i] = Math.trunc(Math.log(sclData[i]) / logDown);
      }

      const descChunks: Uint8Array[] = [];
      const maskOut = new Uint8Array(n);
      let totalAccepted = 0;

      for (let oct = 0; oct < pyramid.length; ++oct) {
        const indices: number[] = [];
        for (let i = 0; i < n; ++i) {
          if (octaves[i] === oct) indices.push(i);
        }
        if (indices.length === 0) continue;
        const scale = Math.pow(this.downscale, oct);
        const subPts = new Float64Array(indices.length * 2);
        const subOri = pyramid[0].dtype === 'float32' ? new Float32Array(indices.length) : new Float64Array(indices.length);
        for (let k = 0; k < indices.length; ++k) {
          const idx = indices[k];
          subPts[2 * k] = kpData[2 * idx] / scale;
          subPts[2 * k + 1] = kpData[2 * idx + 1] / scale;
          subOri[k] = oriData[idx];
        }
        const [bits, mask] = this._extract_octave(
          pyramid[oct],
          new NDArray(subPts, [indices.length, 2], 'float64'),
          new NDArray(subOri, [indices.length], pyramid[0].dtype),
        );
        const mData = mask.data as Uint8Array;
        for (let k = 0; k < indices.length; ++k) {
          maskOut[indices[k]] = mData[k];
        }
        descChunks.push(bits.data as Uint8Array);
        totalAccepted += bits.shape[0];
      }

      const fullDesc = new Uint8Array(totalAccepted * 256);
      let off = 0;
      for (const ch of descChunks) {
        fullDesc.set(ch, off);
        off += ch.length;
      }
      this.descriptors = new NDArray(fullDesc, [totalAccepted, 256], 'bool');
      this.mask_ = new NDArray(maskOut, [n], 'bool');
    }

    detect_and_extract(image: ArrayLikeInput): void {
      this._runDetect(image, true);
    }
  }

  // -------------------------------------------------------------------------
  // Class 5: SIFT
  // -------------------------------------------------------------------------
  class SIFT {
    upsampling: number;
    n_octaves: number;
    n_scales: number;
    sigma_min: number;
    sigma_in: number;
    c_dog: number;
    c_edge: number;
    n_bins: number;
    lambda_ori: number;
    c_max: number;
    lambda_descr: number;
    n_hist: number;
    n_ori: number;
    delta_min: number;
    float_dtype: 'float32' | 'float64' | null = null;
    scalespace_sigmas: NDArray | null = null;
    keypoints: NDArray | null = null;
    positions: NDArray | null = null;
    sigmas: NDArray | null = null;
    scales: NDArray | null = null;
    orientations: NDArray | null = null;
    octaves: NDArray | null = null;
    descriptors: NDArray | null = null;

    constructor(
      upsampling: number | {
        upsampling?: number; n_octaves?: number; n_scales?: number; sigma_min?: number;
        sigma_in?: number; c_dog?: number; c_edge?: number; n_bins?: number;
        lambda_ori?: number; c_max?: number; lambda_descr?: number; n_hist?: number; n_ori?: number;
      } = 2,
      n_octaves = 8,
      n_scales = 3,
      sigma_min = 1.6,
      sigma_in = 0.5,
      c_dog = 0.04 / 3,
      c_edge = 10,
      n_bins = 36,
      lambda_ori = 1.5,
      c_max = 0.8,
      lambda_descr = 6,
      n_hist = 4,
      n_ori = 8,
    ) {
      if (isOptionsObject(upsampling)) {
        const o = upsampling;
        upsampling = o.upsampling ?? 2;
        n_octaves = o.n_octaves ?? 8;
        n_scales = o.n_scales ?? 3;
        sigma_min = o.sigma_min ?? 1.6;
        sigma_in = o.sigma_in ?? 0.5;
        c_dog = o.c_dog ?? 0.04 / 3;
        c_edge = o.c_edge ?? 10;
        n_bins = o.n_bins ?? 36;
        lambda_ori = o.lambda_ori ?? 1.5;
        c_max = o.c_max ?? 0.8;
        lambda_descr = o.lambda_descr ?? 6;
        n_hist = o.n_hist ?? 4;
        n_ori = o.n_ori ?? 8;
      }
      if (upsampling !== 1 && upsampling !== 2 && upsampling !== 4) {
        throw new Error('upsampling must be 1, 2 or 4');
      }
      this.upsampling = upsampling;
      this.n_octaves = n_octaves;
      this.n_scales = n_scales;
      this.sigma_min = sigma_min / upsampling;
      this.sigma_in = sigma_in;
      this.c_dog =
        n_scales === 3
          ? c_dog
          : ((Math.pow(2, 1 / n_scales) - 1) / (Math.pow(2, 1 / 3) - 1)) * c_dog;
      this.c_edge = c_edge;
      this.n_bins = n_bins;
      this.lambda_ori = lambda_ori;
      this.c_max = c_max;
      this.lambda_descr = lambda_descr;
      this.n_hist = n_hist;
      this.n_ori = n_ori;
      this.delta_min = 1 / upsampling;
    }

    get deltas(): NDArray {
      const dt = this.float_dtype ?? 'float64';
      const arr = NDArray.zeros([this.n_octaves], dt);
      const buf = arr.data as Float32Array | Float64Array;
      for (let i = 0; i < this.n_octaves; ++i) {
        buf[i] = this.delta_min * Math.pow(2, i);
      }
      return arr;
    }

    _resolvedOptions(image: NDArray) {
      if (image.ndim !== 2) throw new Error('SIFT expects a 2D image');
      const maxOct = Math.floor(Math.log2((Math.min(image.shape[0], image.shape[1]) * this.upsampling) / 12) + 1);
      const octaves = Math.min(this.n_octaves, maxOct);
      const rawCDog =
        (this.c_dog * (Math.pow(2, 1 / 3) - 1)) / (Math.pow(2, 1 / this.n_scales) - 1);
      return {
        upsampling: this.upsampling | 0,
        n_octaves: octaves | 0,
        n_scales: this.n_scales | 0,
        sigma_min: this.sigma_min * this.upsampling,
        sigma_in: this.sigma_in,
        c_dog: rawCDog,
        c_edge: this.c_edge,
        n_bins: this.n_bins | 0,
        lambda_ori: this.lambda_ori,
        c_max: this.c_max,
        lambda_descr: this.lambda_descr,
        n_hist: this.n_hist | 0,
        n_ori: this.n_ori | 0,
      };
    }

    _updateScalespace(arr: NDArray, nOct: number): void {
      this.float_dtype = arr.dtype === 'float32' ? 'float32' : 'float64';
      this.n_octaves = nOct;
      const cols = this.n_scales + 3;
      const out = NDArray.zeros([nOct, cols], this.float_dtype);
      const buf = out.data as Float32Array | Float64Array;
      const deltas = this.deltas.data as Float32Array | Float64Array;
      for (let o = 0; o < nOct; ++o) {
        const ratio = deltas[o] / deltas[0];
        for (let s = 0; s < cols; ++s) {
          buf[o * cols + s] = ratio * Math.pow(2, s / this.n_scales) * this.sigma_min;
        }
      }
      this.scalespace_sigmas = out;
    }

    detect(image: ArrayLikeInput): void {
      this._runDetect(image, false);
    }

    detect_and_extract(image: ArrayLikeInput): void {
      this._runDetect(image, true);
    }

    _runDetect(image: ArrayLikeInput, describe: boolean): void {
      const arr = asNDArray(image);
      const opts = this._resolvedOptions(arr);
      this._updateScalespace(arr, opts.n_octaves);
      try {
        const res = withInputBuffer(mod, arr, (ptr, dt, sh) =>
          mod.feature_sift_detect(
            ptr, dt, sh,
            opts.upsampling, opts.n_octaves, opts.n_scales, opts.sigma_min, opts.sigma_in,
            opts.c_dog, opts.c_edge, opts.n_bins, opts.lambda_ori, opts.c_max,
            opts.lambda_descr, opts.n_hist, opts.n_ori, describe,
          ),
        );
        if (res.descriptor_has_zero_norm) {
          throw new Error('SIFT requires nonzero finite descriptor norms');
        }
        const pos = readOutputArray(mod, res.positions);
        const sig = readOutputArray(mod, res.sigmas);
        const ori = readOutputArray(mod, res.orientations);
        const scl = readOutputArray(mod, res.scales);
        const oct = readOutputArray(mod, res.octaves);
        const desc = readOutputArray(mod, res.descriptors);

        if (scl.size === 0) {
          throw new Error(
            'SIFT found no features. Try passing in an image containing greater intensity contrasts between adjacent pixels.',
          );
        }
        this.positions = res.promoted_positions || this.float_dtype === 'float64' ? pos : pos.astype('float32');
        this.sigmas = sig;
        this.orientations = ori;
        this.scales = scl;
        this.octaves = res.multiple_orientations ? oct : oct.astype('float64');
        if (describe) this.descriptors = desc;

        const kpBuf = new Int32Array(this.positions.size);
        const pData = this.positions.data as Float32Array | Float64Array;
        for (let i = 0; i < kpBuf.length; ++i) kpBuf[i] = Math.round(pData[i]);
        this.keypoints = new NDArray(kpBuf, [...this.positions.shape], 'int32');
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }

    extract(image: ArrayLikeInput): void {
      if (!this.scales || !this.positions || !this.sigmas || !this.orientations || !this.octaves) {
        throw new Error('detect() must be called before extract()');
      }
      const arr = asNDArray(image);
      const opts = this._resolvedOptions(arr);
      this._updateScalespace(arr, opts.n_octaves);

      const n = this.scales.size;
      const packed = new Float64Array(n * 6);
      const pos = this.positions.data as any;
      const sig = this.sigmas.data as any;
      const ori = this.orientations.data as any;
      const scl = this.scales.data as any;
      const oct = this.octaves.data as any;
      for (let i = 0; i < n; ++i) {
        packed[6 * i] = Number(pos[2 * i]);
        packed[6 * i + 1] = Number(pos[2 * i + 1]);
        packed[6 * i + 2] = Number(sig[i]);
        packed[6 * i + 3] = Number(ori[i]);
        packed[6 * i + 4] = Number(scl[i]);
        packed[6 * i + 5] = Number(oct[i]);
      }
      const kpNd = new NDArray(packed, [n, 6], 'float64');
      try {
        this.descriptors = withInputBuffer(mod, arr, (iPtr, iDt, iSh) =>
          withInputBuffer(mod, kpNd, (kPtr, kDt, kSh) =>
            readOutputArray(
              mod,
              mod.feature_sift_extract(
                iPtr, iDt, iSh,
                opts.upsampling, opts.n_octaves, opts.n_scales, opts.sigma_min, opts.sigma_in,
                opts.c_dog, opts.c_edge, opts.n_bins, opts.lambda_ori, opts.c_max,
                opts.lambda_descr, opts.n_hist, opts.n_ori,
                kPtr, kDt, kSh,
              ),
            ),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Blob detectors: blob_dog, blob_log, blob_doh
  // -------------------------------------------------------------------------
  function parseSigmaPair(val: number | readonly [number, number]): [number, number] {
    if (typeof val === 'number') return [val, val];
    return [val[0], val[1]];
  }

  function runBlobDetect(
    methodInt: number,
    image: ArrayLikeInput,
    min_sigma: number | readonly [number, number],
    max_sigma: number | readonly [number, number],
    steps: number,
    threshold: number | null,
    overlap: number,
    log_scale: boolean,
    threshold_rel: number | null,
    exclude_border: boolean | number | readonly [number, number],
  ): NDArray {
    const arr = asNDArray(image);
    const scalarSigma = typeof min_sigma === 'number' && typeof max_sigma === 'number';
    const lo = parseSigmaPair(min_sigma);
    const hi = parseSigmaPair(max_sigma);
    const scalesFlat: number[] = [];

    if (methodInt === 0) {
      const count = Math.trunc((Math.log(hi[0] / lo[0]) / Math.log(steps) + 1 + Math.log(hi[1] / lo[1]) / Math.log(steps) + 1) / 2);
      for (let i = 0; i <= count; ++i) {
        scalesFlat.push(lo[0] * Math.pow(steps, i), lo[1] * Math.pow(steps, i));
      }
    } else if (methodInt === 1) {
      for (let i = 0; i < steps; ++i) {
        const t = steps > 1 ? i / (steps - 1) : 0;
        const s0 = log_scale ? lo[0] * Math.pow(hi[0] / lo[0], t) : lo[0] + t * (hi[0] - lo[0]);
        const s1 = log_scale ? lo[1] * Math.pow(hi[1] / lo[1], t) : lo[1] + t * (hi[1] - lo[1]);
        scalesFlat.push(s0, s1);
      }
    } else {
      for (let i = 0; i < steps; ++i) {
        const t = steps > 1 ? i / (steps - 1) : 0;
        const s = log_scale ? lo[0] * Math.pow(hi[0] / lo[0], t) : lo[0] + t * (hi[0] - lo[0]);
        scalesFlat.push(s, s);
      }
    }

    let br = 0;
    let bc = 0;
    if (typeof exclude_border === 'boolean') {
      br = bc = exclude_border ? 1 : 0;
    } else if (typeof exclude_border === 'number') {
      br = bc = exclude_border | 0;
    } else {
      br = exclude_border[0] | 0;
      bc = exclude_border[1] | 0;
    }

    const normalization = methodInt === 0 ? 1 / (steps - 1) : 1.0;
    const scalesVec = toVecDouble(mod, scalesFlat);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.feature_blob_detect(
            ptr,
            dt,
            sh,
            methodInt,
            scalesVec,
            scalarSigma,
            normalization,
            threshold !== null && threshold !== undefined,
            threshold ?? 0,
            threshold_rel !== null && threshold_rel !== undefined,
            threshold_rel ?? 0,
            overlap,
            br,
            bc,
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      scalesVec.delete();
    }
  }

  function blob_dog(
    image: ArrayLikeInput,
    min_sigma: number | readonly [number, number] = 1,
    max_sigma: number | readonly [number, number] = 50,
    sigma_ratio = 1.6,
    threshold: number | null = 0.5,
    overlap = 0.5,
    options: { threshold_rel?: number | null; exclude_border?: boolean | number | readonly [number, number] } = {},
  ): NDArray {
    return runBlobDetect(
      0,
      image,
      min_sigma,
      max_sigma,
      sigma_ratio,
      threshold,
      overlap,
      false,
      options.threshold_rel ?? null,
      options.exclude_border ?? false,
    );
  }

  function blob_log(
    image: ArrayLikeInput,
    min_sigma: number | readonly [number, number] = 1,
    max_sigma: number | readonly [number, number] = 50,
    num_sigma = 10,
    threshold: number | null = 0.2,
    overlap = 0.5,
    log_scale: boolean | { threshold_rel?: number | null; exclude_border?: boolean | number | readonly [number, number] } = false,
    options: { threshold_rel?: number | null; exclude_border?: boolean | number | readonly [number, number] } = {},
  ): NDArray {
    if (isOptionsObject(log_scale)) {
      options = log_scale;
      log_scale = false;
    }
    return runBlobDetect(
      1,
      image,
      min_sigma,
      max_sigma,
      num_sigma,
      threshold,
      overlap,
      Boolean(log_scale),
      options.threshold_rel ?? null,
      options.exclude_border ?? false,
    );
  }

  function blob_doh(
    image: ArrayLikeInput,
    min_sigma = 1,
    max_sigma = 30,
    num_sigma = 10,
    threshold: number | null = 0.01,
    overlap = 0.5,
    log_scale: boolean | { threshold_rel?: number | null } = false,
    options: { threshold_rel?: number | null } = {},
  ): NDArray {
    if (isOptionsObject(log_scale)) {
      options = log_scale;
      log_scale = false;
    }
    return runBlobDetect(
      2,
      image,
      min_sigma,
      max_sigma,
      num_sigma,
      threshold,
      overlap,
      Boolean(log_scale),
      options.threshold_rel ?? null,
      false,
    );
  }

  // -------------------------------------------------------------------------
  // Canny
  // -------------------------------------------------------------------------
  function canny(
    image: ArrayLikeInput,
    sigma = 1.0,
    low_threshold: number | null = null,
    high_threshold: number | null = null,
    mask: ArrayLikeInput | null = null,
    use_quantiles = false,
    options: { mode?: BorderMode; cval?: number } = {},
  ): NDArray {
    const mode = options.mode ?? 'constant';
    const cval = options.cval ?? 0.0;
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iSh) =>
        withOptionalInputBuffer(mod, mask, (mPtr, mDt, mSh) =>
          readOutputArray(
            mod,
            mod.feature_canny(
              iPtr,
              iDt,
              iSh,
              mPtr,
              mDt,
              mSh,
              sigma,
              low_threshold !== null && low_threshold !== undefined,
              low_threshold ?? 0,
              high_threshold !== null && high_threshold !== undefined,
              high_threshold ?? 0,
              Boolean(use_quantiles),
              mode,
              cval,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  // -------------------------------------------------------------------------
  // Corner detectors & structure tensor / Hessian / shape index / eigen
  // -------------------------------------------------------------------------
  function corner_fast(image: ArrayLikeInput, n = 12, threshold = 0.15): NDArray {
    return withWasmInput(mod, image, (ptr, dt, sh) =>
      readOutputArray(mod, mod.feature_corner_fast(ptr, dt, sh, n | 0, threshold)),
    );
  }

  function corner_moravec(image: ArrayLikeInput, window_size = 1): NDArray {
    return withWasmInput(mod, image, (ptr, dt, sh) =>
      readOutputArray(mod, mod.feature_corner_moravec(ptr, dt, sh, window_size | 0)),
    );
  }

  function corner_orientations(image: ArrayLikeInput, corners: ArrayLikeInput, mask: ArrayLikeInput): NDArray {
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iSh) =>
        withInputBuffer(mod, corners, (cPtr, cDt, cSh) =>
          withInputBuffer(mod, mask, (mPtr, mDt, mSh) =>
            readOutputArray(mod, mod.feature_corner_orientations(iPtr, iDt, iSh, cPtr, cDt, cSh, mPtr, mDt, mSh)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function corner_kitchen_rosenfeld(image: ArrayLikeInput, mode: BorderMode | [BorderMode, BorderMode] = 'constant', cval = 0): NDArray {
    const m0 = Array.isArray(mode) ? mode[0] : mode;
    const m1 = Array.isArray(mode) ? mode[1] : mode;
    return withWasmInput(mod, image, (ptr, dt, sh) =>
      readOutputArray(mod, mod.feature_corner_kitchen_rosenfeld(ptr, dt, sh, m0, m1, cval)),
    );
  }

  function structure_tensor(
    image: ArrayLikeInput,
    sigma: number | readonly number[] = 1,
    mode: BorderMode | readonly BorderMode[] = 'constant',
    cval = 0,
    order: 'rc' | 'xy' = 'rc',
  ): NDArray[] {
    const arr = asNDArray(image);
    const ndim = arr.ndim;
    if (order !== 'rc' && order !== 'xy') throw new Error("order must be 'rc' or 'xy'");
    if (order === 'xy' && ndim > 2) throw new Error("order='xy' is only supported for 2D images");
    const sigmas = Array.isArray(sigma) ? [...sigma] : new Array<number>(ndim).fill(Number(sigma));
    const modes: string[] = Array.isArray(mode) ? [...mode] : new Array<string>(ndim).fill(mode as string);
    const sigmasVec = toVecDouble(mod, sigmas);
    const modesVec = toVecString(mod, modes);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArrayList(mod, mod.feature_structure_tensor(ptr, dt, sh, sigmasVec, modesVec, cval, order === 'xy')),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      modesVec.delete();
      sigmasVec.delete();
    }
  }

  function runCornerResponse(image: ArrayLikeInput, sigma: number | readonly number[], methodInt: number, param: number): NDArray[] {
    const arr = asNDArray(image);
    if (arr.ndim !== 2) {
      throw new Error('Corner response detectors expect 2D image (3 structure tensor fields)');
    }
    const s0 = Array.isArray(sigma) ? Number(sigma[0]) : Number(sigma);
    const s1 = Array.isArray(sigma) ? Number(sigma[1] ?? s0) : s0;
    try {
      if (methodInt === 3 && typeof mod.feature_corner_detector_multi === 'function') {
        return withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArrayList(mod, mod.feature_corner_detector_multi(ptr, dt, sh, s0, s1, methodInt, param)),
        );
      }
      if (methodInt !== 3 && typeof mod.feature_corner_detector === 'function') {
        return [
          withInputBuffer(mod, arr, (ptr, dt, sh) =>
            readOutputArray(mod, mod.feature_corner_detector(ptr, dt, sh, s0, s1, methodInt, param)),
          ),
        ];
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
    const fields = structure_tensor(arr, sigma, 'constant', 0, 'rc');
    if (fields.length !== 3) {
      throw new Error('Corner response detectors expect 2D image (3 structure tensor fields)');
    }
    try {
      return withInputBuffer(mod, fields[0], (p0, d0, s0_) =>
        withInputBuffer(mod, fields[1], (p1, d1, s1_) =>
          withInputBuffer(mod, fields[2], (p2, d2, s2_) =>
            readOutputArrayList(mod, mod.feature_corner_response_from_tensor(p0, d0, s0_, p1, d1, s1_, p2, d2, s2_, methodInt, param)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function corner_harris(image: ArrayLikeInput, method: 'k' | 'eps' = 'k', k = 0.05, eps = 1e-6, sigma = 1): NDArray {
    if (method !== 'k' && method !== 'eps') {
      throw new Error(`Invalid corner_harris method: ${method}`);
    }
    return runCornerResponse(image, sigma, method === 'k' ? 0 : 1, method === 'k' ? k : eps)[0];
  }

  function corner_shi_tomasi(image: ArrayLikeInput, sigma = 1): NDArray {
    return runCornerResponse(image, sigma, 2, 0)[0];
  }

  function corner_foerstner(image: ArrayLikeInput, sigma = 1): [NDArray, NDArray] {
    const res = runCornerResponse(image, sigma, 3, 0);
    return [res[0], res[1]];
  }

  function symmetricEigenvalues(elems: readonly ArrayLikeInput[] | NDArray): NDArray {
    const fields: NDArray[] = elems instanceof NDArray
      ? Array.from({ length: elems.shape[0] }, (_, i) => {
          const sliceSize = elems.size / elems.shape[0];
          const sub = elems.data.subarray(i * sliceSize, (i + 1) * sliceSize);
          return new NDArray(sub, elems.shape.slice(1), elems.dtype);
        })
      : elems.map((e) => asNDArray(e));
    if (fields.length === 0) throw new Error('Expected non-empty tensor elements');
    const targetDt = fields[0].dtype === 'float32' ? 'float32' : 'float64';
    const normFields = fields.map((f) => (f.dtype === targetDt ? f : f.astype(targetDt)));
    const shape = normFields[0].shape;

    const ptrs: number[] = [];
    const ptrVec = new mod.feature_VectorUIntPtr();
    const shapeVec = toVecDouble(mod, shape);
    try {
      for (const f of normFields) {
        const byteLen = Math.max(1, f.data.byteLength);
        const ptr = mod._malloc(byteLen);
        if (!ptr) throw new Error('WASM _malloc failed');
        ptrs.push(ptr);
        if (f.data.byteLength > 0) {
          mod.HEAPU8.set(new Uint8Array(f.data.buffer, f.data.byteOffset, f.data.byteLength), ptr);
        }
        ptrVec.push_back(ptr);
      }
      const dtCode = targetDt === 'float32' ? 9 : 10;
      return readOutputArray(mod, mod.feature_symmetric_eigenvalues(ptrVec, dtCode, shapeVec));
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      shapeVec.delete();
      ptrVec.delete();
      for (const p of ptrs) mod._free(p);
    }
  }

  function hessian_matrix_eigvals(H_elems: readonly ArrayLikeInput[] | NDArray): NDArray {
    return symmetricEigenvalues(H_elems);
  }

  function structure_tensor_eigenvalues(A_elems: readonly ArrayLikeInput[] | NDArray): NDArray {
    return symmetricEigenvalues(A_elems);
  }

  function hessian_matrix(
    image: ArrayLikeInput,
    sigma: number | readonly number[] = 1,
    mode: BorderMode | readonly BorderMode[] = 'constant',
    cval = 0,
    order: 'rc' | 'xy' = 'rc',
    use_gaussian_derivatives: boolean | null = null,
  ): NDArray[] {
    const arr = asNDArray(image);
    const ndim = arr.ndim;
    if (order !== 'rc' && order !== 'xy') throw new Error("order must be 'rc' or 'xy'");
    const gaussianDeriv = use_gaussian_derivatives === true;
    const sigmas = Array.isArray(sigma) ? [...sigma] : new Array<number>(ndim).fill(Number(sigma));
    const modes: string[] = Array.isArray(mode) ? [...mode] : new Array<string>(ndim).fill(mode as string);
    const sigmasVec = toVecDouble(mod, sigmas);
    const modesVec = toVecString(mod, modes);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArrayList(
          mod,
          mod.feature_hessian_matrix(ptr, dt, sh, sigmasVec, modesVec, cval, order === 'xy', gaussianDeriv),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      modesVec.delete();
      sigmasVec.delete();
    }
  }

  function hessian_matrix_det(image: ArrayLikeInput, sigma: number | readonly number[] = 1, approximate = true): NDArray {
    const arr = asNDArray(image);
    const sigmas = Array.isArray(sigma) ? [...sigma] : new Array<number>(arr.ndim).fill(Number(sigma));
    const sigmasVec = toVecDouble(mod, sigmas);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(mod, mod.feature_hessian_matrix_det(ptr, dt, sh, sigmasVec, Boolean(approximate))),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      sigmasVec.delete();
    }
  }

  function shape_index(image: ArrayLikeInput, sigma = 1, mode: BorderMode = 'constant', cval = 0): NDArray {
    const sigmasVec = toVecDouble(mod, [sigma, sigma]);
    const modesVec = toVecString(mod, [mode, mode]);
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(mod, mod.feature_shape_index(ptr, dt, sh, sigmasVec, modesVec, cval)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      modesVec.delete();
      sigmasVec.delete();
    }
  }

  // -------------------------------------------------------------------------
  // peak_local_max, corner_peaks, corner_subpix
  // -------------------------------------------------------------------------
  function runPeakLocalMax(
    image: ArrayLikeInput,
    min_distance: number,
    threshold_abs: number | null,
    threshold_rel: number | null,
    exclude_border: boolean | number | readonly [number, number],
    num_peaks: number,
    footprint: ArrayLikeInput | null,
    labels: ArrayLikeInput | null,
    num_peaks_per_label: number,
    p_norm: number,
    suppressConnected: boolean,
    indices: boolean,
  ): NDArray {
    void footprint;
    const arr = asNDArray(image);
    let br = 0;
    let bc = 0;
    if (typeof exclude_border === 'boolean') {
      br = bc = exclude_border ? min_distance : 0;
    } else if (typeof exclude_border === 'number') {
      br = bc = Math.max(0, exclude_border | 0);
    } else {
      br = Math.max(0, exclude_border[0] | 0);
      bc = Math.max(0, exclude_border[1] | 0);
    }
    const normInt = p_norm === Infinity ? 0 : p_norm === 1 ? 1 : p_norm === 2 ? 2 : 3;
    try {
      return withInputBuffer(mod, arr, (iPtr, iDt, iSh) =>
        withOptionalInputBuffer(mod, labels, (lPtr, lDt, lSh) =>
          readOutputArray(
            mod,
            mod.feature_peak_local_max(
              iPtr, iDt, iSh,
              lPtr, lDt, lSh,
              min_distance | 0,
              threshold_abs !== null && threshold_abs !== undefined,
              threshold_abs ?? 0,
              threshold_rel !== null && threshold_rel !== undefined,
              threshold_rel ?? 0,
              br, bc,
              num_peaks,
              num_peaks_per_label,
              normInt,
              p_norm,
              suppressConnected,
              indices,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function peak_local_max(
    image: ArrayLikeInput,
    min_distance = 1,
    threshold_abs: number | null = null,
    threshold_rel: number | null = null,
    exclude_border: boolean | number | readonly [number, number] = true,
    num_peaks = Infinity,
    footprint: ArrayLikeInput | null = null,
    labels: ArrayLikeInput | null = null,
    num_peaks_per_label = Infinity,
    p_norm = Infinity,
  ): NDArray {
    return runPeakLocalMax(
      image, min_distance, threshold_abs, threshold_rel, exclude_border,
      num_peaks, footprint, labels, num_peaks_per_label, p_norm, false, true,
    );
  }

  function corner_peaks(
    image: ArrayLikeInput,
    min_distance = 1,
    threshold_abs: number | null = null,
    threshold_rel: number | null = null,
    exclude_border: boolean | number | readonly [number, number] = true,
    indices = true,
    num_peaks = Infinity,
    footprint: ArrayLikeInput | null = null,
    labels: ArrayLikeInput | null = null,
    options: { num_peaks_per_label?: number; p_norm?: number } = {},
  ): NDArray {
    return runPeakLocalMax(
      image, min_distance, threshold_abs, threshold_rel, exclude_border,
      num_peaks, footprint, labels, options.num_peaks_per_label ?? Infinity,
      options.p_norm ?? Infinity, true, indices,
    );
  }

  function corner_subpix(
    image: ArrayLikeInput,
    corners: ArrayLikeInput,
    window_size = 11,
    alpha = 0.99,
  ): NDArray {
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iSh) =>
        withInputBuffer(mod, corners, (cPtr, cDt, cSh) =>
          readOutputArray(mod, mod.feature_corner_subpix(iPtr, iDt, iSh, cPtr, cDt, cSh, window_size | 0, alpha)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  // -------------------------------------------------------------------------
  // Feature descriptors: daisy, hog, local_binary_pattern, match_template, multiblock_lbp, multiscale_basic_features
  // -------------------------------------------------------------------------
  function daisy(
    image: ArrayLikeInput,
    step = 4,
    radius = 15,
    rings = 3,
    histograms = 8,
    orientations = 8,
    normalization: 'off' | 'l1' | 'l2' | 'daisy' = 'l1',
    sigmas: number[] | null = null,
    ring_radii: number[] | null = null,
    visualize = false,
  ): NDArray | [NDArray, NDArray] {
    if (!(normalization in DAISY_NORMS)) {
      throw new Error(`Unsupported DAISY normalization: ${normalization}`);
    }
    const effectiveRadius = ring_radii && ring_radii.length > 0 ? ring_radii[ring_radii.length - 1] : radius;
    const count = sigmas ? sigmas.length - 1 : ring_radii ? ring_radii.length : rings;
    const scales = sigmas
      ? sigmas.slice(0, count + 1)
      : (() => {
          const s0 = (effectiveRadius * 1) / (2 * count);
          const arr = [s0];
          for (let i = 1; i <= count; ++i) arr.push((effectiveRadius * i) / (2 * count));
          return arr;
        })();
    const radii = ring_radii
      ? ring_radii
      : Array.from({ length: count }, (_, i) => (effectiveRadius * (i + 1)) / count);

    const sigmasVec = toVecDouble(mod, scales);
    const radiiVec = toVecDouble(mod, radii);
    try {
      const desc = withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.feature_daisy(
            ptr, dt, sh, step | 0, effectiveRadius | 0, count | 0, histograms | 0,
            orientations | 0, DAISY_NORMS[normalization], sigmasVec, radiiVec,
          ),
        ),
      );
      if (visualize) {
        const imgArr = asNDArray(image);
        const vis = NDArray.zeros([imgArr.shape[0], imgArr.shape[1], 3], 'float64');
        return [desc, vis];
      }
      return desc;
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      radiiVec.delete();
      sigmasVec.delete();
    }
  }

  function hog(
    image: ArrayLikeInput,
    orientations = 9,
    pixels_per_cell: readonly [number, number] = [8, 8],
    cells_per_block: readonly [number, number] = [3, 3],
    block_norm: 'L1' | 'L1-sqrt' | 'L2' | 'L2-Hys' = 'L2-Hys',
    visualize = false,
    transform_sqrt = false,
    feature_vector = true,
    options: { channel_axis?: number | null } = {},
  ): NDArray | [NDArray, NDArray] {
    if (!(block_norm in HOG_NORMS)) {
      throw new Error(`Unsupported HOG block_norm: ${block_norm}`);
    }
    let arr = asNDArray(image);
    if (options.channel_axis !== undefined && options.channel_axis !== null && arr.ndim === 3) {
      const ax = options.channel_axis < 0 ? arr.ndim + options.channel_axis : options.channel_axis;
      if (ax !== 2) arr = arr.moveaxis(ax, 2);
    }
    try {
      const res = withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArrayList(
          mod,
          mod.feature_hog(
            ptr, dt, sh, orientations | 0, pixels_per_cell[0] | 0, pixels_per_cell[1] | 0,
            cells_per_block[0] | 0, cells_per_block[1] | 0, HOG_NORMS[block_norm],
            Boolean(visualize), Boolean(transform_sqrt), Boolean(feature_vector),
          ),
        ),
      );
      return visualize ? [res[0], res[1]] : res[0];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function local_binary_pattern(
    image: ArrayLikeInput,
    P: number,
    R: number,
    method: 'default' | 'ror' | 'uniform' | 'nri_uniform' | 'var' = 'default',
  ): NDArray {
    const code = LBP_METHODS[method.toLowerCase()];
    if (code === undefined) throw new Error(`Unsupported LBP method: ${method}`);
    return withWasmInput(mod, image, (ptr, dt, sh) =>
      readOutputArray(mod, mod.feature_local_binary_pattern(ptr, dt, sh, P | 0, R, code)),
    );
  }

  function match_template(
    image: ArrayLikeInput,
    template: ArrayLikeInput,
    pad_input = false,
    mode = 'constant',
    constant_values = 0,
  ): NDArray {
    void mode;
    try {
      return withInputBuffer(mod, image, (iPtr, iDt, iSh) =>
        withInputBuffer(mod, template, (tPtr, tDt, tSh) =>
          readOutputArray(mod, mod.feature_match_template(iPtr, iDt, iSh, tPtr, tDt, tSh, Boolean(pad_input), constant_values)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function multiblock_lbp(int_image: ArrayLikeInput, r: number, c: number, width: number, height: number): number {
    try {
      return withInputBuffer(mod, int_image, (ptr, dt, sh) =>
        mod.feature_multiblock_lbp(ptr, dt, sh, r | 0, c | 0, width | 0, height | 0),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function multiscale_basic_features(
    image: ArrayLikeInput,
    intensity = true,
    edges = true,
    texture = true,
    sigma_min = 0.5,
    sigma_max = 16,
    num_sigma: number | null = null,
    workers: number | null = null,
    options: { channel_axis?: number | null } = {},
  ): NDArray {
    void workers;
    let arr = asNDArray(image);
    if (options.channel_axis !== undefined && options.channel_axis !== null && arr.ndim === 3) {
      const ax = options.channel_axis < 0 ? arr.ndim + options.channel_axis : options.channel_axis;
      if (ax !== 2) arr = arr.moveaxis(ax, 2);
    }
    const start = Math.log2(sigma_min);
    const stop = Math.log2(sigma_max);
    const count = num_sigma === null || num_sigma === undefined ? Math.trunc(stop - start + 1) : num_sigma;
    const sigmas: number[] = [];
    for (let i = 0; i < count; ++i) {
      const t = count > 1 ? start + ((stop - start) * i) / (count - 1) : start;
      sigmas.push(Math.pow(2, t));
    }
    const sigmasVec = toVecDouble(mod, sigmas);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.feature_multiscale_basic_features(ptr, dt, sh, Boolean(intensity), Boolean(edges), Boolean(texture), sigmasVec),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      sigmasVec.delete();
    }
  }

  // -------------------------------------------------------------------------
  // Fisher Vector & GMM learning
  // -------------------------------------------------------------------------
  function learn_gmm(
    descriptors: ArrayLikeInput | readonly ArrayLikeInput[],
    options: { n_modes?: number; gm_args?: Record<string, any> | null } = {},
  ): DiagonalGMM {
    const n_modes = options.n_modes ?? 32;
    const gm_args = options.gm_args ?? {};
    const maxIter = gm_args.max_iter ?? 100;
    const tol = gm_args.tol ?? 1e-3;
    const regCovar = gm_args.reg_covar ?? 1e-6;
    const seed = gm_args.random_state ?? 0;

    let data: NDArray;
    if (Array.isArray(descriptors) && descriptors.length > 0 && (descriptors[0] instanceof NDArray || ArrayBuffer.isView(descriptors[0]) || Array.isArray((descriptors[0] as any)[0]))) {
      const parts = (descriptors as ArrayLikeInput[]).map((d) => asNDArray(d).astype('float64'));
      const totalRows = parts.reduce((acc, p) => acc + p.shape[0], 0);
      const dims = parts[0].shape[1];
      const stacked = new Float64Array(totalRows * dims);
      let off = 0;
      for (const p of parts) {
        stacked.set(p.data as Float64Array, off);
        off += p.size;
      }
      data = new NDArray(stacked, [totalRows, dims], 'float64');
    } else {
      data = asNDArray(descriptors as ArrayLikeInput).astype('float64');
    }

    const [N, D] = data.shape;
    const K = Math.min(n_modes, N);
    const x = data.data as Float64Array;
    const rng = new SeededRng(seed || 1);

    // K-means++ initialization for initial centers
    const meansBuf = new Float64Array(K * D);
    const firstIdx = rng.integers(0, N);
    meansBuf.set(x.subarray(firstIdx * D, (firstIdx + 1) * D), 0);
    const minDist2 = new Float64Array(N).fill(Infinity);
    for (let k = 1; k < K; ++k) {
      let totalD = 0;
      for (let i = 0; i < N; ++i) {
        let d2 = 0;
        for (let d = 0; d < D; ++d) {
          const diff = x[i * D + d] - meansBuf[(k - 1) * D + d];
          d2 += diff * diff;
        }
        if (d2 < minDist2[i]) minDist2[i] = d2;
        totalD += minDist2[i];
      }
      let target = rng.random() * totalD;
      let chosen = N - 1;
      for (let i = 0; i < N; ++i) {
        target -= minDist2[i];
        if (target <= 0) {
          chosen = i;
          break;
        }
      }
      meansBuf.set(x.subarray(chosen * D, (chosen + 1) * D), k * D);
    }

    // Initialize weights uniform, covariances = global variance + regCovar
    let weights = new NDArray(new Float64Array(K).fill(1 / K), [K], 'float64');
    let means = new NDArray(meansBuf, [K, D], 'float64');
    const covBuf = new Float64Array(K * D);
    const precCholBuf = new Float64Array(K * D);
    const globalMean = new Float64Array(D);
    for (let i = 0; i < N; ++i) {
      for (let d = 0; d < D; ++d) globalMean[d] += x[i * D + d];
    }
    for (let d = 0; d < D; ++d) globalMean[d] /= N;
    const globalVar = new Float64Array(D);
    for (let i = 0; i < N; ++i) {
      for (let d = 0; d < D; ++d) {
        const diff = x[i * D + d] - globalMean[d];
        globalVar[d] += diff * diff;
      }
    }
    for (let d = 0; d < D; ++d) globalVar[d] = Math.max(regCovar, globalVar[d] / N + regCovar);
    for (let k = 0; k < K; ++k) {
      for (let d = 0; d < D; ++d) {
        covBuf[k * D + d] = globalVar[d];
        precCholBuf[k * D + d] = 1 / Math.sqrt(globalVar[d]);
      }
    }
    let covariances = new NDArray(covBuf, [K, D], 'float64');
    let precChol = new NDArray(precCholBuf, [K, D], 'float64');

    let prevBound = -Infinity;
    let lowerBound = -Infinity;
    let converged = false;
    let nIter = 0;

    for (let iter = 1; iter <= maxIter; ++iter) {
      nIter = iter;
      const [logDens, logResp] = withInputBuffer(mod, data, (dPtr, dDt, dSh) =>
        withInputBuffer(mod, weights, (wPtr, wDt, wSh) =>
          withInputBuffer(mod, means, (mPtr, mDt, mSh) =>
            withInputBuffer(mod, precChol, (pPtr, pDt, pSh) =>
              readOutputArrayList(
                mod,
                mod.feature_diagonal_gmm_expectation(dPtr, dDt, dSh, wPtr, wDt, wSh, mPtr, mDt, mSh, pPtr, pDt, pSh),
              ),
            ),
          ),
        ),
      );
      const ld = logDens.data as Float64Array;
      let sumLd = 0;
      for (let i = 0; i < ld.length; ++i) sumLd += ld[i];
      lowerBound = sumLd / N;

      const mStep = withInputBuffer(mod, data, (dPtr, dDt, dSh) =>
        withInputBuffer(mod, logResp, (lrPtr, lrDt, lrSh) =>
          readOutputArrayList(mod, mod.feature_diagonal_gmm_maximization(dPtr, dDt, dSh, lrPtr, lrDt, lrSh, regCovar)),
        ),
      );
      weights = mStep[0];
      means = mStep[1];
      covariances = mStep[2];
      precChol = mStep[3];

      if (Math.abs(lowerBound - prevBound) < tol) {
        converged = true;
        break;
      }
      prevBound = lowerBound;
    }

    return {
      n_components: K,
      covariance_type: 'diag',
      weights_: weights,
      means_: means,
      covariances_: covariances,
      precisions_cholesky_: precChol,
      converged_: converged,
      n_iter_: nIter,
      lower_bound_: lowerBound,
    };
  }

  function fisher_vector(
    descriptors: ArrayLikeInput,
    gmm: DiagonalGMM,
    options: { improved?: boolean; alpha?: number } = {},
  ): NDArray {
    const improved = options.improved ?? false;
    const alpha = options.alpha ?? 0.5;
    const descArr = asNDArray(descriptors).astype('float64');
    try {
      return withInputBuffer(mod, descArr, (dPtr, dDt, dSh) =>
        withInputBuffer(mod, gmm.weights_, (wPtr, wDt, wSh) =>
          withInputBuffer(mod, gmm.means_, (mPtr, mDt, mSh) =>
            withInputBuffer(mod, gmm.precisions_cholesky_, (pPtr, pDt, pSh) =>
              withInputBuffer(mod, gmm.covariances_, (cPtr, cDt, cSh) =>
                readOutputArray(
                  mod,
                  mod.feature_fisher_vector(
                    dPtr, dDt, dSh, wPtr, wDt, wSh, mPtr, mDt, mSh, pPtr, pDt, pSh, cPtr, cDt, cSh,
                    Boolean(improved), improved ? alpha : 0.5,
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

  // -------------------------------------------------------------------------
  // GLCM: graycomatrix, graycoprops
  // -------------------------------------------------------------------------
  function graycomatrix(
    image: ArrayLikeInput,
    distances: readonly number[],
    angles: readonly number[],
    levels: number | null = null,
    symmetric = false,
    normed = false,
  ): NDArray {
    const arr = asNDArray(image);
    if (arr.dtype === 'float32' || arr.dtype === 'float64') {
      throw new Error('Float images are not supported by graycomatrix. Convert the image to an unsigned integer type.');
    }
    if (levels === null || levels === undefined) {
      if (arr.dtype !== 'uint8' && arr.dtype !== 'int8') {
        throw new Error('The levels argument is required for data types other than uint8.');
      }
      levels = 256;
    }
    const distVec = toVecDouble(mod, distances);
    const angVec = toVecDouble(mod, angles);
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.feature_graycomatrix(ptr, dt, sh, distVec, angVec, levels | 0, Boolean(symmetric), Boolean(normed)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      angVec.delete();
      distVec.delete();
    }
  }

  function graycoprops(P: ArrayLikeInput, prop = 'contrast'): NDArray {
    return withWasmInput(mod, P, (ptr, dt, sh) =>
      readOutputArray(mod, mod.feature_graycoprops(ptr, dt, sh, prop)),
    );
  }

  // -------------------------------------------------------------------------
  // Haar-like features & drawing
  // -------------------------------------------------------------------------
  function resolveHaarKinds(feature_type: string | readonly string[] | null): number[] {
    if (feature_type === null || feature_type === undefined) return [0, 1, 2, 3, 4];
    const list = typeof feature_type === 'string' ? [feature_type] : feature_type;
    return list.map((name) => {
      const idx = HAAR_FAMILIES.indexOf(name as any);
      if (idx === -1) throw new Error(`Unknown Haar feature type: ${name}`);
      return idx;
    });
  }

  function haar_like_feature_coord(
    width: number,
    height: number,
    feature_type: string | readonly string[] | null = null,
  ): [Array<Array<[[number, number], [number, number]]>>, string[]] {
    const kinds = resolveHaarKinds(feature_type);
    if (kinds.length === 0) throw new Error('feature_type cannot be empty');
    const kindsVec = toVecInt(mod, kinds);
    try {
      const res = mod.feature_haar_like_feature_coord(width | 0, height | 0, kindsVec);
      const rectsArr = readOutputArray(mod, res.rectangles);
      const countsArr = readOutputArray(mod, res.rect_counts);
      const typesVec = res.types;
      const types: string[] = [];
      try {
        for (let i = 0; i < typesVec.size(); ++i) types.push(typesVec.get(i));
      } finally {
        typesVec.delete();
      }
      const rects = rectsArr.data as Int32Array;
      const counts = countsArr.data as Int32Array;
      const coords: Array<Array<[[number, number], [number, number]]>> = [];
      let off = 0;
      for (let i = 0; i < counts.length; ++i) {
        const b = counts[i];
        const feat: Array<[[number, number], [number, number]]> = [];
        for (let j = 0; j < b; ++j) {
          feat.push([
            [rects[off], rects[off + 1]],
            [rects[off + 2], rects[off + 3]],
          ]);
          off += 4;
        }
        coords.push(feat);
      }
      return [coords, types];
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      kindsVec.delete();
    }
  }

  function haar_like_feature(
    int_image: ArrayLikeInput,
    r: number,
    c: number,
    width: number,
    height: number,
    feature_type: string | readonly string[] | null = null,
    feature_coord: Array<Array<[[number, number], [number, number]]>> | null = null,
  ): NDArray {
    const imgArr = asNDArray(int_image);
    if (imgArr.ndim !== 2) throw new Error('int_image must be 2D');
    const [H, W] = imgArr.shape;
    if (r < 0 || c < 0 || width <= 0 || height <= 0 || r + height > H || c + width > W) {
      throw new Error('Haar window lies outside the integral image ROI');
    }

    // Extract contiguous ROI [r:r+height, c:c+width]
    const roi = NDArray.zeros([height, width], imgArr.dtype);
    const src = imgArr.data as any;
    const dst = roi.data as any;
    for (let y = 0; y < height; ++y) {
      for (let x = 0; x < width; ++x) {
        dst[y * width + x] = src[(r + y) * W + (c + x)];
      }
    }

    if (feature_coord === null || feature_coord === undefined) {
      const kinds = resolveHaarKinds(feature_type);
      if (!kinds.some((k) => width >= HAAR_TILES[k][0] && height >= HAAR_TILES[k][1])) {
        throw new Error('need at least one array to concatenate');
      }
      const kindsVec = toVecInt(mod, kinds);
      try {
        return withInputBuffer(mod, roi, (ptr, dt, sh) =>
          readOutputArray(mod, mod.feature_haar_generated_values(ptr, dt, sh, kindsVec)),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      } finally {
        kindsVec.delete();
      }
    }

    const typesList = typeof feature_type === 'string' ? [feature_type] : feature_type ?? [];
    if (typesList.length !== feature_coord.length) {
      throw new Error('Inconsistent size between feature coordinates and feature types.');
    }
    const kinds = resolveHaarKinds(typesList);
    const rectsFlat: number[] = [];
    for (const feat of feature_coord) {
      for (const box of feat) {
        rectsFlat.push(box[0][0] | 0, box[0][1] | 0, box[1][0] | 0, box[1][1] | 0);
      }
    }
    const kindsVec = toVecInt(mod, kinds);
    const rectsVec = toVecInt(mod, rectsFlat);
    try {
      return withInputBuffer(mod, roi, (ptr, dt, sh) =>
        readOutputArray(mod, mod.feature_haar_selected_values(ptr, dt, sh, kindsVec, rectsVec)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      rectsVec.delete();
      kindsVec.delete();
    }
  }

  function draw_haar_like_feature(
    image: ArrayLikeInput,
    r: number,
    c: number,
    width: number,
    height: number,
    feature_coord: Array<Array<[[number, number], [number, number]]>>,
    color_positive_block: readonly [number, number, number] = [1.0, 0.0, 0.0],
    color_negative_block: readonly [number, number, number] = [0.0, 1.0, 0.0],
    alpha = 0.5,
    max_n_features: number | null = null,
    rng: number | SeededRng | null = null,
  ): NDArray {
    void width;
    void height;
    const rectsFlat: number[] = [];
    const rectCounts: number[] = [];
    for (const feat of feature_coord) {
      rectCounts.push(feat.length);
      for (const box of feat) {
        rectsFlat.push(box[0][0] | 0, box[0][1] | 0, box[1][0] | 0, box[1][1] | 0);
      }
    }
    const selection: number[] = [];
    const hasSelection = max_n_features !== null && max_n_features !== undefined;
    if (hasSelection) {
      const n = feature_coord.length;
      const k = Math.min(max_n_features!, n);
      const gen = rng instanceof SeededRng ? rng.clone() : new SeededRng(rng ?? 1);
      const pool = Array.from({ length: n }, (_, i) => i);
      for (let i = 0; i < k; ++i) {
        const idx = gen.integers(i, n);
        const tmp = pool[i];
        pool[i] = pool[idx];
        pool[idx] = tmp;
        selection.push(pool[i]);
      }
    }

    const rectsVec = toVecInt(mod, rectsFlat);
    const countsVec = toVecInt(mod, rectCounts);
    const selVec = toVecInt(mod, selection);
    const posVec = toVecDouble(mod, color_positive_block);
    const negVec = toVecDouble(mod, color_negative_block);
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.feature_draw_haar_like_feature(
            ptr, dt, sh, r | 0, c | 0, rectsVec, countsVec, selVec, hasSelection, posVec, negVec, alpha,
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      negVec.delete();
      posVec.delete();
      selVec.delete();
      countsVec.delete();
      rectsVec.delete();
    }
  }

  function draw_multiblock_lbp(
    image: ArrayLikeInput,
    r: number,
    c: number,
    width: number,
    height: number,
    lbp_code = 0,
    color_greater_block: readonly [number, number, number] = [1, 1, 1],
    color_less_block: readonly [number, number, number] = [0, 0.69, 0.96],
    alpha = 0.5,
  ): NDArray {
    const gVec = toVecDouble(mod, color_greater_block);
    const lVec = toVecDouble(mod, color_less_block);
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          mod.feature_draw_multiblock_lbp(ptr, dt, sh, r | 0, c | 0, width | 0, height | 0, lbp_code | 0, gVec, lVec, alpha),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      lVec.delete();
      gVec.delete();
    }
  }

  // -------------------------------------------------------------------------
  // match_descriptors & plot_matched_features
  // -------------------------------------------------------------------------
  function match_descriptors(
    descriptors1: ArrayLikeInput,
    descriptors2: ArrayLikeInput,
    metric: string | null = null,
    p = 2,
    max_distance = Infinity,
    cross_check = true,
    max_ratio = 1.0,
  ): NDArray {
    try {
      return withInputBuffer(mod, descriptors1, (p1, d1, s1) =>
        withInputBuffer(mod, descriptors2, (p2, d2, s2) =>
          readOutputArray(
            mod,
            mod.feature_match_descriptors(
              p1, d1, s1, p2, d2, s2, metric ?? '', p, max_distance, Boolean(cross_check), max_ratio,
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function plot_matched_features(
    image0: ArrayLikeInput,
    image1: ArrayLikeInput,
    options: {
      keypoints0: ArrayLikeInput;
      keypoints1: ArrayLikeInput;
      matches: ArrayLikeInput;
      ax?: any;
      keypoints_color?: string;
      matches_color?: string | string[] | null;
      only_matches?: boolean;
      alignment?: 'horizontal' | 'vertical';
    },
  ): {
    image: NDArray;
    keypoints0: NDArray;
    keypoints1: NDArray;
    matches: NDArray;
    lines: Array<[[number, number], [number, number]]>;
    colors: Array<string | [number, number, number]>;
    alignment: 'horizontal' | 'vertical';
  } {
    const img0 = asNDArray(image0);
    const img1 = asNDArray(image1);
    const kp0 = asNDArray(options.keypoints0);
    const kp1 = asNDArray(options.keypoints1);
    const matches = asNDArray(options.matches);
    const alignment = options.alignment ?? 'horizontal';
    if (alignment !== 'horizontal' && alignment !== 'vertical') {
      throw new Error("alignment must be 'horizontal' or 'vertical'");
    }

    const h = Math.max(img0.shape[0], img1.shape[0]);
    const w = Math.max(img0.shape[1], img1.shape[1]);
    const dy = alignment === 'horizontal' ? 0 : h;
    const dx = alignment === 'horizontal' ? w : 0;
    const extraDims = img0.shape.slice(2);
    const outH = img0.shape[0] === img1.shape[0] && img0.shape[1] === img1.shape[1] && alignment === 'vertical'
      ? img0.shape[0] + img1.shape[0]
      : alignment === 'horizontal'
        ? h
        : h + img1.shape[0];
    const outW = img0.shape[0] === img1.shape[0] && img0.shape[1] === img1.shape[1] && alignment === 'horizontal'
      ? img0.shape[1] + img1.shape[1]
      : alignment === 'horizontal'
        ? w + img1.shape[1]
        : w;
    const ch = extraDims.length ? extraDims[0] : 1;
    const combined = NDArray.zeros(extraDims.length ? [outH, outW, ...extraDims] : [outH, outW], 'float64');
    const cBuf = combined.data as Float64Array;
    const s0 = img0.dtype === 'uint8' ? 1 / 255 : 1;
    const s1 = img1.dtype === 'uint8' ? 1 / 255 : 1;
    const d0 = img0.data as any;
    const d1 = img1.data as any;

    for (let y = 0; y < img0.shape[0]; ++y) {
      for (let x = 0; x < img0.shape[1]; ++x) {
        for (let k = 0; k < ch; ++k) {
          cBuf[(y * outW + x) * ch + k] = Number(d0[(y * img0.shape[1] + x) * ch + k]) * s0;
        }
      }
    }
    const rOff = img0.shape[0] === img1.shape[0] && img0.shape[1] === img1.shape[1] ? (alignment === 'vertical' ? img0.shape[0] : 0) : dy;
    const cOff = img0.shape[0] === img1.shape[0] && img0.shape[1] === img1.shape[1] ? (alignment === 'horizontal' ? img0.shape[1] : 0) : dx;
    for (let y = 0; y < img1.shape[0]; ++y) {
      for (let x = 0; x < img1.shape[1]; ++x) {
        for (let k = 0; k < ch; ++k) {
          cBuf[((y + rOff) * outW + (x + cOff)) * ch + k] = Number(d1[(y * img1.shape[1] + x) * ch + k]) * s1;
        }
      }
    }

    const nMatches = matches.shape[0];
    const mData = matches.data as any;
    const kp0Data = kp0.data as any;
    const kp1Data = kp1.data as any;
    const lines: Array<[[number, number], [number, number]]> = [];
    for (let i = 0; i < nMatches; ++i) {
      const idx0 = Number(mData[2 * i]);
      const idx1 = Number(mData[2 * i + 1]);
      lines.push([
        [Number(kp0Data[2 * idx0 + 1]), Number(kp0Data[2 * idx0])],
        [Number(kp1Data[2 * idx1 + 1]) + cOff, Number(kp1Data[2 * idx1]) + rOff],
      ]);
    }

    const rng = new SeededRng(0);
    const colors: Array<string | [number, number, number]> = [];
    if (options.matches_color === null || options.matches_color === undefined) {
      for (let i = 0; i < nMatches; ++i) colors.push([rng.random(), rng.random(), rng.random()]);
    } else if (typeof options.matches_color === 'string') {
      for (let i = 0; i < nMatches; ++i) colors.push(options.matches_color);
    } else {
      for (let i = 0; i < nMatches; ++i) colors.push(options.matches_color[i]);
    }

    const ax = options.ax;
    if (ax && typeof ax.imshow === 'function') {
      ax.imshow(combined);
    }
    if (ax && typeof ax.putImageData === 'function' && typeof ImageData !== 'undefined') {
      const imgData = combined.toImageData();
      ax.putImageData(new ImageData(imgData.data as any, imgData.width, imgData.height), 0, 0);
      if (typeof ax.beginPath === 'function') {
        for (let i = 0; i < lines.length; ++i) {
          const col = colors[i];
          ax.strokeStyle = Array.isArray(col)
            ? `rgb(${Math.round(col[0] * 255)}, ${Math.round(col[1] * 255)}, ${Math.round(col[2] * 255)})`
            : col;
          ax.beginPath();
          ax.moveTo(lines[i][0][0], lines[i][0][1]);
          ax.lineTo(lines[i][1][0], lines[i][1][1]);
          ax.stroke();
        }
      }
    }

    return {
      image: combined,
      keypoints0: kp0,
      keypoints1: kp1,
      matches,
      lines,
      colors,
      alignment,
    };
  }

  return {
    BRIEF,
    CENSURE,
    Cascade,
    ORB,
    SIFT,
    blob_dog,
    blob_doh,
    blob_log,
    canny,
    corner_fast,
    corner_foerstner,
    corner_harris,
    corner_kitchen_rosenfeld,
    corner_moravec,
    corner_orientations,
    corner_peaks,
    corner_shi_tomasi,
    corner_subpix,
    daisy,
    draw_haar_like_feature,
    draw_multiblock_lbp,
    fisher_vector,
    graycomatrix,
    graycoprops,
    haar_like_feature,
    haar_like_feature_coord,
    hessian_matrix,
    hessian_matrix_det,
    hessian_matrix_eigvals,
    hog,
    learn_gmm,
    local_binary_pattern,
    match_descriptors,
    match_template,
    multiblock_lbp,
    multiscale_basic_features,
    peak_local_max,
    plot_matched_features,
    shape_index,
    structure_tensor,
    structure_tensor_eigenvalues,
  };
}
