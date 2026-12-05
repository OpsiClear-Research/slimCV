import {
  NDArray,
  asNDArray,
  readOutputArray,
  readOutputArrayList,
  toVecDouble,
  translateWasmError,
  withInputBuffer,
} from '../ndarray.js';
import { AnyTypedArray, SlimCVWasmModule } from '../types.js';

export type ArrayLikeInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

export interface SegmenterClassifier {
  fit(X: NDArray, y: NDArray): any;
  predict(X: NDArray): NDArray | AnyTypedArray | number[];
}

export interface TrainableSegmenterOptions {
  clf?: SegmenterClassifier | null;
  features_func?: ((image: NDArray) => ArrayLikeInput) | null;
}

export interface ManualSegmentationOptions {
  alpha?: number;
  return_all?: boolean;
  selections?: ReadonlyArray<ReadonlyArray<readonly [number, number]>>;
}

interface TreeNode {
  leaf: boolean;
  label: number;
  feature?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

class DefaultRandomForestClassifier implements SegmenterClassifier {
  private readonly nEstimators: number;
  private readonly maxDepth: number;
  private readonly minSamplesSplit: number;
  private trees: TreeNode[] = [];
  private classes: number[] = [];
  private nFeatures = 0;
  private fitted = false;

  constructor(nEstimators = 25, maxDepth = 12, minSamplesSplit = 2) {
    this.nEstimators = nEstimators;
    this.maxDepth = maxDepth;
    this.minSamplesSplit = minSamplesSplit;
  }

  fit(X: NDArray, y: NDArray): this {
    const xArr = asNDArray(X);
    const yArr = asNDArray(y);
    if (xArr.ndim !== 2) {
      throw new Error(`Expected 2D feature matrix, got ${xArr.ndim}D`);
    }
    const [nSamples, nFeat] = xArr.shape;
    if (yArr.size !== nSamples) {
      throw new Error(`Number of samples in X (${nSamples}) and y (${yArr.size}) must match`);
    }
    if (nSamples === 0) {
      throw new Error('Cannot fit classifier on 0 labeled samples');
    }

    this.nFeatures = nFeat;
    const classSet = new Set<number>();
    const yNums = new Int32Array(nSamples);
    for (let i = 0; i < nSamples; ++i) {
      const lbl = Math.trunc(Number((yArr.data as any)[i]));
      yNums[i] = lbl;
      classSet.add(lbl);
    }
    this.classes = Array.from(classSet).sort((a, b) => a - b);
    const classIndex = new Map<number, number>();
    this.classes.forEach((c, idx) => classIndex.set(c, idx));
    const yIdx = new Int32Array(nSamples);
    for (let i = 0; i < nSamples; ++i) {
      yIdx[i] = classIndex.get(yNums[i])!;
    }

    const xData = new Float64Array(nSamples * nFeat);
    for (let i = 0; i < xData.length; ++i) {
      xData[i] = Number((xArr.data as any)[i]);
    }

    const nClasses = this.classes.length;
    const maxFeat = Math.max(1, Math.floor(Math.sqrt(nFeat)));
    let rngState = 0x9e3779b9;
    const nextRand = () => {
      rngState = (rngState + 0x6d2b79f5) >>> 0;
      let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };

    const majorityLabel = (indices: Int32Array): number => {
      const counts = new Int32Array(nClasses);
      for (let i = 0; i < indices.length; ++i) {
        counts[yIdx[indices[i]]]++;
      }
      let bestIdx = 0;
      for (let c = 1; c < nClasses; ++c) {
        if (counts[c] > counts[bestIdx]) bestIdx = c;
      }
      return this.classes[bestIdx];
    };

    const giniImpurity = (counts: Int32Array, total: number): number => {
      if (total <= 0) return 0;
      let sumSq = 0;
      for (let c = 0; c < nClasses; ++c) {
        const p = counts[c] / total;
        sumSq += p * p;
      }
      return 1.0 - sumSq;
    };

    const buildTree = (indices: Int32Array, depth: number): TreeNode => {
      const n = indices.length;
      if (n === 0) return { leaf: true, label: this.classes[0] };
      const firstClass = yIdx[indices[0]];
      let pure = true;
      for (let i = 1; i < n; ++i) {
        if (yIdx[indices[i]] !== firstClass) {
          pure = false;
          break;
        }
      }
      if (pure || depth >= this.maxDepth || n < this.minSamplesSplit) {
        return { leaf: true, label: majorityLabel(indices) };
      }

      // Sample maxFeat candidate features without replacement
      const featPool = Array.from({ length: nFeat }, (_, i) => i);
      for (let i = 0; i < maxFeat; ++i) {
        const j = i + Math.floor(nextRand() * (nFeat - i));
        const tmp = featPool[i];
        featPool[i] = featPool[j];
        featPool[j] = tmp;
      }

      let bestGain = 0;
      let bestFeat = -1;
      let bestThresh = 0;

      const totalCounts = new Int32Array(nClasses);
      for (let i = 0; i < n; ++i) totalCounts[yIdx[indices[i]]]++;
      const parentGini = giniImpurity(totalCounts, n);

      const leftCounts = new Int32Array(nClasses);
      const rightCounts = new Int32Array(nClasses);

      for (let fi = 0; fi < maxFeat; ++fi) {
        const feat = featPool[fi];
        // Sort indices by feature value
        const pairs = new Array<{ idx: number; val: number }>(n);
        for (let i = 0; i < n; ++i) {
          const sampleIdx = indices[i];
          pairs[i] = { idx: sampleIdx, val: xData[sampleIdx * nFeat + feat] };
        }
        pairs.sort((a, b) => a.val - b.val);

        leftCounts.fill(0);
        rightCounts.set(totalCounts);
        for (let i = 0; i < n - 1; ++i) {
          const c = yIdx[pairs[i].idx];
          leftCounts[c]++;
          rightCounts[c]--;
          if (pairs[i].val === pairs[i + 1].val) continue;
          const leftN = i + 1;
          const rightN = n - leftN;
          const gain = parentGini - (leftN / n) * giniImpurity(leftCounts, leftN) - (rightN / n) * giniImpurity(rightCounts, rightN);
          if (gain > bestGain) {
            bestGain = gain;
            bestFeat = feat;
            bestThresh = 0.5 * (pairs[i].val + pairs[i + 1].val);
          }
        }
      }

      if (bestFeat === -1) {
        return { leaf: true, label: majorityLabel(indices) };
      }

      const leftList: number[] = [];
      const rightList: number[] = [];
      for (let i = 0; i < n; ++i) {
        const sIdx = indices[i];
        if (xData[sIdx * nFeat + bestFeat] <= bestThresh) leftList.push(sIdx);
        else rightList.push(sIdx);
      }
      if (leftList.length === 0 || rightList.length === 0) {
        return { leaf: true, label: majorityLabel(indices) };
      }
      return {
        leaf: false,
        label: majorityLabel(indices),
        feature: bestFeat,
        threshold: bestThresh,
        left: buildTree(Int32Array.from(leftList), depth + 1),
        right: buildTree(Int32Array.from(rightList), depth + 1),
      };
    };

    this.trees = [];
    for (let t = 0; t < this.nEstimators; ++t) {
      const boot = new Int32Array(nSamples);
      for (let i = 0; i < nSamples; ++i) {
        boot[i] = Math.floor(nextRand() * nSamples);
      }
      this.trees.push(buildTree(boot, 0));
    }
    this.fitted = true;
    return this;
  }

  predict(X: NDArray): NDArray {
    if (!this.fitted) {
      throw new Error('This RandomForestClassifier instance is not fitted yet.');
    }
    const xArr = asNDArray(X);
    if (xArr.ndim !== 2) {
      throw new Error(`Expected 2D feature matrix, got ${xArr.ndim}D`);
    }
    const [nSamples, nFeat] = xArr.shape;
    if (nFeat !== this.nFeatures) {
      throw new Error(`x must consist of vectors of length ${this.nFeatures}, got ${nFeat}`);
    }

    const out = new Int32Array(nSamples);
    const votes = new Map<number, number>();
    for (let i = 0; i < nSamples; ++i) {
      votes.clear();
      const rowOff = i * nFeat;
      for (let t = 0; t < this.trees.length; ++t) {
        let node = this.trees[t];
        while (!node.leaf) {
          const v = Number((xArr.data as any)[rowOff + node.feature!]);
          node = v <= node.threshold! ? node.left! : node.right!;
        }
        votes.set(node.label, (votes.get(node.label) ?? 0) + 1);
      }
      let bestLabel = this.classes[0];
      let bestCount = -1;
      for (const c of this.classes) {
        const cnt = votes.get(c) ?? 0;
        if (cnt > bestCount) {
          bestCount = cnt;
          bestLabel = c;
        }
      }
      out[i] = bestLabel;
    }
    return new NDArray(out, [nSamples], 'int32');
  }
}

function pointInPolygonFallback(
  rows: readonly number[],
  cols: readonly number[],
  h: number,
  w: number,
  out: Int32Array,
  label: number,
): void {
  const n = rows.length;
  if (n < 3) return;
  let minR = Infinity, maxR = -Infinity, minC = Infinity, maxC = -Infinity;
  for (let i = 0; i < n; ++i) {
    if (rows[i] < minR) minR = rows[i];
    if (rows[i] > maxR) maxR = rows[i];
    if (cols[i] < minC) minC = cols[i];
    if (cols[i] > maxC) maxC = cols[i];
  }
  const r0 = Math.max(0, Math.floor(minR));
  const r1 = Math.min(h - 1, Math.ceil(maxR));
  const c0 = Math.max(0, Math.floor(minC));
  const c1 = Math.min(w - 1, Math.ceil(maxC));

  for (let r = r0; r <= r1; ++r) {
    for (let c = c0; c <= c1; ++c) {
      let inside = false;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const ri = rows[i], ci = cols[i];
        const rj = rows[j], cj = cols[j];
        const intersect = ((ri > r) !== (rj > r)) &&
          (c < ((cj - ci) * (r - ri)) / (rj - ri) + ci);
        if (intersect) inside = !inside;
      }
      if (inside) out[r * w + c] = label;
    }
  }
}

export function createFutureModule(mod: SlimCVWasmModule) {
  function defaultMultiscaleFeatures(image: ArrayLikeInput): NDArray {
    const img = asNDArray(image);
    const sigmas = [0.5, 1, 2, 4, 8, 16];
    const sigmasVec = toVecDouble(mod, sigmas);
    try {
      return withInputBuffer(mod, img, (ptr, dt, sh) =>
        readOutputArray(mod, mod.future_multiscale_basic_features(ptr, dt, sh, true, true, true, sigmasVec)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      sigmasVec.delete();
    }
  }

  function fit_segmenter<T extends SegmenterClassifier>(
    labels: ArrayLikeInput,
    features: ArrayLikeInput,
    clf: T,
  ): T {
    const lblArr = asNDArray(labels);
    const featArr = asNDArray(features);
    if (featArr.ndim !== lblArr.ndim + 1) {
      throw new Error('features must have one more dimension than labels');
    }
    for (let i = 0; i < lblArr.ndim; ++i) {
      if (lblArr.shape[i] !== featArr.shape[i]) {
        throw new Error('labels and features spatial dimensions must match');
      }
    }
    let XTrain: NDArray;
    let yTrain: NDArray;
    try {
      [XTrain, yTrain] = withInputBuffer(mod, lblArr, (pLbl, dtLbl, shLbl) =>
        withInputBuffer(mod, featArr, (pFeat, dtFeat, shFeat) =>
          readOutputArrayList(mod, mod.future_segment_gather_training(pLbl, dtLbl, shLbl, pFeat, dtFeat, shFeat)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
    clf.fit(XTrain, yTrain);
    return clf;
  }

  function predict_segmenter(features: ArrayLikeInput, clf: SegmenterClassifier): NDArray {
    let feat = asNDArray(features);
    const origShape = [...feat.shape];
    if (origShape.length > 2) {
      const nFeat = origShape[origShape.length - 1];
      const nPix = feat.size / nFeat;
      feat = feat.reshape(nPix, nFeat);
    }
    let predictedRaw: NDArray | AnyTypedArray | number[];
    try {
      predictedRaw = clf.predict(feat);
    } catch (err: any) {
      const msg = String(err?.message ?? err);
      if (msg.toLowerCase().includes('not fitted')) {
        throw new Error(
          'You must train the classifier `clf` first, for example with the `fit_segmenter` function.',
        );
      }
      if (msg.includes('x must consist of vectors of length')) {
        throw new Error(`${msg}\nMaybe you did not use the same type of features for training the classifier.`);
      }
      throw err;
    }
    const predArr = asNDArray(predictedRaw);
    const outShape = origShape.slice(0, -1);
    return predArr.reshape(...(outShape.length > 0 ? outShape : [predArr.size]));
  }

  class TrainableSegmenter {
    clf: SegmenterClassifier;
    features_func: (image: NDArray) => ArrayLikeInput;
    features: NDArray | null = null;

    constructor(
      clfOrOptions: SegmenterClassifier | TrainableSegmenterOptions | null = null,
      features_func: ((image: NDArray) => ArrayLikeInput) | null = null,
    ) {
      let resolvedClf: SegmenterClassifier | null = null;
      let resolvedFeatFn: ((image: NDArray) => ArrayLikeInput) | null = features_func;

      if (
        clfOrOptions &&
        typeof clfOrOptions === 'object' &&
        typeof (clfOrOptions as any).fit !== 'function' &&
        ('clf' in clfOrOptions || 'features_func' in clfOrOptions)
      ) {
        const opts = clfOrOptions as TrainableSegmenterOptions;
        resolvedClf = opts.clf ?? null;
        resolvedFeatFn = opts.features_func ?? resolvedFeatFn;
      } else {
        resolvedClf = clfOrOptions as SegmenterClassifier | null;
      }

      this.clf = resolvedClf ?? new DefaultRandomForestClassifier();
      this.features_func = resolvedFeatFn ?? defaultMultiscaleFeatures;
    }

    compute_features(image: ArrayLikeInput): NDArray {
      const img = asNDArray(image);
      this.features = asNDArray(this.features_func(img));
      return this.features;
    }

    fit(image: ArrayLikeInput, labels: ArrayLikeInput): this {
      this.compute_features(image);
      fit_segmenter(labels, this.features!, this.clf);
      return this;
    }

    predict(image: ArrayLikeInput): NDArray {
      const img = asNDArray(image);
      const feats = this.features_func(img);
      return predict_segmenter(feats, this.clf);
    }
  }

  function stampPolygonInto(
    vertices: ReadonlyArray<readonly [number, number]>,
    h: number,
    w: number,
    out: Int32Array,
    label: number,
  ): void {
    if (vertices.length === 0) return;
    const cols: number[] = [];
    const rows: number[] = [];
    for (const [x, y] of vertices) {
      cols.push(Number(x));
      rows.push(Number(y));
    }

    const outPtr = mod._malloc(Math.max(4, out.byteLength));
    if (!outPtr) {
      throw new Error(`WASM _malloc(${out.byteLength}) failed`);
    }
    const outShapeVec = toVecDouble(mod, [h, w]);
    const rowsVec = toVecDouble(mod, rows);
    const colsVec = toVecDouble(mod, cols);
    let stamped = false;
    try {
      mod.HEAPU8.set(new Uint8Array(out.buffer, out.byteOffset, out.byteLength), outPtr);
      stamped = Boolean(mod.future_segment_stamp_polygon(outPtr, outShapeVec, rowsVec, colsVec, label));
      if (stamped) {
        const outBytes = new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
        outBytes.set(mod.HEAPU8.subarray(outPtr, outPtr + out.byteLength));
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      outShapeVec.delete();
      rowsVec.delete();
      colsVec.delete();
      mod._free(outPtr);
    }

    if (!stamped) {
      pointInPolygonFallback(rows, cols, h, w, out, label);
    }
  }

  function runManualSegmentation(
    image: ArrayLikeInput,
    alphaOrOptions: number | ManualSegmentationOptions = 0.4,
    return_all = false,
    selections?: ReadonlyArray<ReadonlyArray<readonly [number, number]>>,
  ): NDArray {
    let retAll = return_all;
    let polys = selections;
    if (typeof alphaOrOptions === 'object' && alphaOrOptions !== null) {
      retAll = alphaOrOptions.return_all ?? return_all;
      polys = alphaOrOptions.selections ?? polys;
    }

    const img = asNDArray(image);
    if (img.ndim !== 2 && img.ndim !== 3) {
      throw new Error('Only 2D grayscale or RGB images are supported.');
    }
    const [h, w] = img.shape;
    const selList = polys ?? [];

    if (retAll) {
      if (selList.length === 0) {
        throw new Error('need at least one selection when return_all=true');
      }
      const stack = new Int32Array(selList.length * h * w);
      for (let i = 0; i < selList.length; ++i) {
        const plane = new Int32Array(h * w);
        stampPolygonInto(selList[i], h, w, plane, i + 1);
        stack.set(plane, i * h * w);
      }
      return new NDArray(stack, [selList.length, h, w], 'int32');
    }

    const out = new Int32Array(h * w);
    for (let i = 0; i < selList.length; ++i) {
      stampPolygonInto(selList[i], h, w, out, i + 1);
    }
    return new NDArray(out, [h, w], 'int32');
  }

  function manual_lasso_segmentation(
    image: ArrayLikeInput,
    alphaOrOptions: number | ManualSegmentationOptions = 0.4,
    return_all = false,
    selections?: ReadonlyArray<ReadonlyArray<readonly [number, number]>>,
  ): NDArray {
    return runManualSegmentation(image, alphaOrOptions, return_all, selections);
  }

  function manual_polygon_segmentation(
    image: ArrayLikeInput,
    alphaOrOptions: number | ManualSegmentationOptions = 0.4,
    return_all = false,
    selections?: ReadonlyArray<ReadonlyArray<readonly [number, number]>>,
  ): NDArray {
    return runManualSegmentation(image, alphaOrOptions, return_all, selections);
  }

  return {
    TrainableSegmenter,
    fit_segmenter,
    manual_lasso_segmentation,
    manual_polygon_segmentation,
    predict_segmenter,
  };
}
