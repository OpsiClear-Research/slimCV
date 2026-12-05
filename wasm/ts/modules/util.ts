import { createSeededRng } from '../helpers.js';
import {
  HeapNDArray,
  NDArray,
  allocTypedArray,
  asNDArray,
  callRawArrayOp,
  dtypeToCode,
  readOutputArray,
  translateWasmError,
  withInputBuffer,
  withWasmInput,
  withPooledVecDouble,
  withPooledVecInt,
} from '../ndarray.js';
import { AnyTypedArray, BorderMode, DTypeName, SlimCVWasmModule } from '../types.js';

export class FailedEstimationAccessError extends Error {
  constructor(message = 'Access to failed estimation result') {
    super(message);
    this.name = 'FailedEstimationAccessError';
  }
}

export class PendingSkimage2Change extends Error {
  constructor(message = 'API usage will silently change or break in skimage2') {
    super(message);
    this.name = 'PendingSkimage2Change';
  }
}

export type ArrayLikeInput = NDArray | HeapNDArray | AnyTypedArray | Uint8ClampedArray | any[];

export interface GridSlice {
  start: number | null;
  stop: number | null;
  step: number | null;
}

export interface CompareImagesOptions {
  method?: 'diff' | 'blend' | 'checkerboard';
  n_tiles?: [number, number] | readonly number[];
}

export interface MontageOptions {
  fill?: 'mean' | number | readonly number[] | NDArray;
  rescale_intensity?: boolean;
  grid_shape?: [number, number] | readonly number[] | null;
  padding_width?: number;
  channel_axis?: number | null;
}

export interface RandomNoiseOptions {
  mode?: 'gaussian' | 'localvar' | 'poisson' | 'salt' | 'pepper' | 's&p' | 'speckle';
  rng?: number | (() => number) | null;
  clip?: boolean;
  mean?: number;
  var?: number;
  amount?: number;
  salt_vs_pepper?: number;
  local_vars?: ArrayLikeInput;
}

export interface ApplyParallelOptions {
  chunks?: number | readonly number[] | readonly (readonly number[])[] | null;
  depth?: number | readonly number[];
  mode?: BorderMode | 'symmetric' | null;
  extra_arguments?: readonly any[];
  extra_keywords?: Record<string, any> | null;
  dtype?: DTypeName | null;
  compute?: boolean | null;
  channel_axis?: number | null;
}

const DTYPE_LIMITS: Record<DTypeName, [number | boolean, number | boolean]> = {
  bool: [false, true],
  uint8: [0, 255],
  int8: [-128, 127],
  uint16: [0, 65535],
  int16: [-32768, 32767],
  uint32: [0, 4294967295],
  int32: [-2147483648, 2147483647],
  uint64: [0, 18446744073709551615],
  int64: [-9223372036854775808, 9223372036854775807],
  float32: [-1, 1],
  float64: [-1, 1],
  complex64: [-1, 1],
  complex128: [-1, 1],
};

function resolveDTypeName(input: ArrayLikeInput | DTypeName): DTypeName {
  if (typeof input === 'string') {
    if (input in DTYPE_LIMITS) return input as DTypeName;
    throw new Error(`Unsupported dtype: ${input}`);
  }
  return asNDArray(input).dtype;
}

interface LookforEntry {
  name: string;
  doc: string;
  summary: string;
}

const LOOKFOR_INDEX: readonly LookforEntry[] = [
  { name: 'color.rgb2gray', doc: 'compute luminance of an rgb image grayscale convert', summary: 'Compute luminance of an RGB image.' },
  { name: 'color.rgb2hsv', doc: 'rgb to hsv color space conversion hue saturation value', summary: 'RGB to HSV color space conversion.' },
  { name: 'color.rgb2lab', doc: 'rgb to cie lab perceptual color space conversion', summary: 'RGB to CIE Lab color space conversion.' },
  { name: 'color.label2rgb', doc: 'return an rgb image where color-coded labels are painted over the image', summary: 'Return an RGB image where color-coded labels are painted over the image.' },
  { name: 'data.camera', doc: 'gray-level camera image cameraman sample dataset', summary: 'Gray-level "camera" image.' },
  { name: 'data.chelsea', doc: 'chelsea the cat rgb sample image', summary: 'Chelsea the cat.' },
  { name: 'data.checkerboard', doc: 'checkerboard 200x200 uint8 sample image', summary: 'Checkerboard image.' },
  { name: 'data.shepp_logan_phantom', doc: 'shepp logan phantom tomography medical test image', summary: 'Shepp Logan Phantom.' },
  { name: 'data.binary_blobs', doc: 'generate synthetic binary image with several rounded blob-like objects', summary: 'Generate synthetic binary image with rounded blobs.' },
  { name: 'draw.line', doc: 'generate line pixel coordinates bresenham', summary: 'Generate line pixel coordinates.' },
  { name: 'draw.disk', doc: 'generate coordinates of pixels within a circle disk', summary: 'Generate coordinates of pixels within circle.' },
  { name: 'draw.polygon', doc: 'generate coordinates of pixels inside a polygon', summary: 'Generate coordinates of pixels inside polygon.' },
  { name: 'exposure.equalize_hist', doc: 'return image after histogram equalization contrast', summary: 'Return image after histogram equalization.' },
  { name: 'exposure.adjust_gamma', doc: 'performs gamma correction on the input image', summary: 'Performs Gamma Correction on the input image.' },
  { name: 'exposure.rescale_intensity', doc: 'return image after stretching or shrinking its intensity levels', summary: 'Return image after stretching or shrinking intensity levels.' },
  { name: 'feature.canny', doc: 'edge filter an image using the canny algorithm edges', summary: 'Edge filter an image using the Canny algorithm.' },
  { name: 'feature.hog', doc: 'extract histogram of oriented gradients features', summary: 'Extract Histogram of Oriented Gradients (HOG) for a given image.' },
  { name: 'feature.multiscale_basic_features', doc: 'local intensity edges texture features at multiple scales', summary: 'Local intensity, edge, and texture features at multiple scales.' },
  { name: 'filters.gaussian', doc: 'multi-dimensional gaussian filter blur smoothing', summary: 'Multi-dimensional Gaussian filter.' },
  { name: 'filters.sobel', doc: 'find edges in an image using the sobel filter gradient', summary: 'Find edges in an image using the Sobel filter.' },
  { name: 'filters.threshold_otsu', doc: 'return threshold value based on otsu method binary', summary: "Return threshold value based on Otsu's method." },
  { name: 'filters.median', doc: 'return local median of an image rank filter denoise', summary: 'Return local median of an image.' },
  { name: 'future.TrainableSegmenter', doc: 'trainable pixel segmentation classifier fit predict', summary: 'Estimator for classifying pixels using local features.' },
  { name: 'future.fit_segmenter', doc: 'fit segmentation classifier on labeled pixels and features', summary: 'Segmentation using labeled pixels and a classifier.' },
  { name: 'future.predict_segmenter', doc: 'segmentation of images using a trained classifier', summary: 'Segmentation of images using a trained classifier.' },
  { name: 'future.manual_lasso_segmentation', doc: 'return a label image based on freeform lasso selections', summary: 'Return a label image based on freeform selections.' },
  { name: 'future.manual_polygon_segmentation', doc: 'return a label image based on polygon selections', summary: 'Return a label image based on polygon selections.' },
  { name: 'graph.route_through_array', doc: 'simple example of how to use the mcp and mcp_geometric classes shortest path', summary: 'Find minimum-cost path through an N-D array.' },
  { name: 'io.imread', doc: 'load an image from file or buffer netpbm bmp pgm ppm', summary: 'Load an image from file or byte buffer.' },
  { name: 'io.imsave', doc: 'save an image to file or buffer netpbm bmp pgm ppm', summary: 'Save an image to file or byte buffer.' },
  { name: 'io.concatenate_images', doc: 'concatenate all images in the image collection into an array', summary: 'Concatenate all images in the collection into an array.' },
  { name: 'measure.label', doc: 'label connected regions of an integer array components', summary: 'Label connected regions of an integer array.' },
  { name: 'measure.regionprops', doc: 'measure properties of labeled image regions', summary: 'Measure properties of labeled image regions.' },
  { name: 'metrics.structural_similarity', doc: 'compute the mean structural similarity index ssim between two images', summary: 'Compute the mean structural similarity index between two images.' },
  { name: 'morphology.binary_erosion', doc: 'return fast binary morphological erosion of an image', summary: 'Return fast binary morphological erosion of an image.' },
  { name: 'morphology.skeletonize', doc: 'compute the skeleton of a binary image thinning', summary: 'Compute the skeleton of a binary image.' },
  { name: 'registration.phase_cross_correlation', doc: 'efficient subpixel image translation registration by cross-correlation fft', summary: 'Efficient subpixel image translation registration by cross-correlation.' },
  { name: 'restoration.denoise_tv_chambolle', doc: 'perform total-variation denoising on n-dimensional images', summary: 'Perform total-variation denoising on n-dimensional images.' },
  { name: 'segmentation.watershed', doc: 'find watershed basins in image flooded from given markers', summary: 'Find watershed basins in image flooded from given markers.' },
  { name: 'segmentation.slic', doc: 'segments image using k-means clustering in color space superpixels', summary: 'Segments image using k-means clustering in Color-(x,y,z) space.' },
  { name: 'transform.resize', doc: 'resize image to match a certain size interpolation', summary: 'Resize image to match a certain size.' },
  { name: 'transform.radon', doc: 'calculate the radon transform of an image given specified projection angles', summary: 'Calculate the radon transform of an image.' },
  { name: 'util.compare_images', doc: 'return an image showing the differences between two images diff blend checkerboard', summary: 'Return an image showing the differences between two images.' },
  { name: 'util.crop', doc: 'crop array ar by crop_width along each dimension', summary: 'Crop array ar by crop_width along each dimension.' },
  { name: 'util.dtype_limits', doc: 'return intensity limits i.e. min max tuple of the image dtype', summary: 'Return intensity limits (min, max) of the image dtype.' },
  { name: 'util.img_as_bool', doc: 'convert an image to boolean format', summary: 'Convert an image to boolean format.' },
  { name: 'util.img_as_float', doc: 'convert an image to floating point format', summary: 'Convert an image to floating point format.' },
  { name: 'util.img_as_float32', doc: 'convert an image to single-precision floating point format', summary: 'Convert an image to single-precision floating point format.' },
  { name: 'util.img_as_float64', doc: 'convert an image to double-precision floating point format', summary: 'Convert an image to double-precision floating point format.' },
  { name: 'util.img_as_int', doc: 'convert an image to 16-bit signed integer format', summary: 'Convert an image to 16-bit signed integer format.' },
  { name: 'util.img_as_ubyte', doc: 'convert an image to unsigned byte format uint8', summary: 'Convert an image to unsigned byte format.' },
  { name: 'util.img_as_uint', doc: 'convert an image to 16-bit unsigned integer format', summary: 'Convert an image to 16-bit unsigned integer format.' },
  { name: 'util.invert', doc: 'invert an image complement', summary: 'Invert an image.' },
  { name: 'util.label_points', doc: 'assign unique integer labels to coordinates on an image mask', summary: 'Assign unique integer labels to coordinates on an image mask.' },
  { name: 'util.lookfor', doc: 'do a keyword search on scikit-image docstrings and print results', summary: 'Do a keyword search on scikit-image docstrings.' },
  { name: 'util.map_array', doc: 'map values from input array from input_vals to output_vals', summary: 'Map values from input array from input_vals to output_vals.' },
  { name: 'util.montage', doc: 'create a montage of several single- or multichannel images grid', summary: 'Create a montage of several single- or multichannel images.' },
  { name: 'util.random_noise', doc: 'function to add random noise of various types to a floating-point image', summary: 'Add random noise of various types to an image.' },
  { name: 'util.regular_grid', doc: 'find n_points regularly spaced along ar_shape', summary: 'Find n_points regularly spaced along ar_shape.' },
  { name: 'util.regular_seeds', doc: 'return an image with regularly spaced seed points', summary: 'Return an image with regularly spaced seed points.' },
  { name: 'util.slice_along_axes', doc: 'slice an image along given axes', summary: 'Slice an image along given axes.' },
  { name: 'util.unique_rows', doc: 'return a matrix with the unique rows of a 2d array', summary: 'Return a matrix with the unique rows of a 2D array.' },
  { name: 'util.view_as_blocks', doc: 'block view of the input n-dimensional array', summary: 'Block view of the input n-dimensional array.' },
  { name: 'util.view_as_windows', doc: 'rolling window view of the input n-dimensional array', summary: 'Rolling window view of the input n-dimensional array.' },
  { name: 'util.apply_parallel', doc: 'map a function in parallel across an array using overlapping chunks', summary: 'Map a function across an array using overlapping chunks.' },
];

function sampleNormalArray(n: number, mean: number, std: number, rng: () => number): Float64Array {
  const out = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let u1 = rng();
    while (u1 <= 1e-15) u1 = rng();
    const u2 = rng();
    const mag = std * Math.sqrt(-2.0 * Math.log(u1));
    const z0 = mag * Math.cos(2.0 * Math.PI * u2) + mean;
    const z1 = mag * Math.sin(2.0 * Math.PI * u2) + mean;
    out[i++] = z0;
    if (i < n) out[i++] = z1;
  }
  return out;
}

function samplePoisson(lambda: number, rng: () => number): number {
  if (lambda <= 0) return 0;
  if (lambda < 30) {
    const l = Math.exp(-lambda);
    let k = 0;
    let p = 1.0;
    do {
      k += 1;
      p *= rng();
    } while (p > l);
    return k - 1;
  }
  const c = 0.767 - 3.36 / lambda;
  const beta = Math.PI / Math.sqrt(3.0 * lambda);
  const alpha = beta * lambda;
  const k = Math.log(c) - lambda - Math.log(beta);
  for (;;) {
    const u = rng();
    if (u <= 0 || u >= 1) continue;
    const x = (alpha - Math.log((1.0 - u) / u)) / beta;
    const n = Math.floor(x + 0.5);
    if (n < 0) continue;
    const v = rng();
    const y = alpha - beta * x;
    const lhs = y + Math.log(v / Math.pow(1.0 + Math.exp(y), 2));
    const rhs = k + n * Math.log(lambda) - lgamma(n + 1);
    if (lhs <= rhs) return n;
  }
}

function lgamma(z: number): number {
  const cof = [
    76.18009172947146, -86.50532032941677, 24.01409824083091,
    -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5,
  ];
  let x = z;
  let y = z;
  let tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; ++j) {
    y += 1;
    ser += cof[j] / y;
  }
  return -tmp + Math.log(2.5066282746310005 * ser / x);
}

function defaultChunks(shape: readonly number[], workers: number): number[][] {
  const subdivisions = Math.max(1, Math.ceil(Math.pow(workers, 1.0 / Math.max(1, shape.length))));
  const chunks: number[][] = [];
  let used = 1;
  for (const length of shape) {
    const regular = Math.floor(length / subdivisions);
    const remainder = length % subdivisions;
    if (used < workers && regular > 0) {
      const part: number[] = [];
      for (let i = 0; i < subdivisions - 1; ++i) part.push(regular);
      part.push(regular + remainder);
      chunks.push(part);
    } else {
      chunks.push([length]);
    }
    used *= subdivisions;
  }
  return chunks;
}

function reflectCoord(idx: number, len: number, mode: string): number {
  if (len <= 1) return 0;
  if (mode === 'nearest' || mode === 'edge') {
    return Math.max(0, Math.min(len - 1, idx));
  }
  if (mode === 'wrap' || mode === 'periodic') {
    const r = idx % len;
    return r < 0 ? r + len : r;
  }
  if (mode === 'mirror') {
    const period = 2 * (len - 1);
    let r = idx % period;
    if (r < 0) r += period;
    return r < len ? r : period - r;
  }
  // 'reflect' / 'symmetric'
  const period = 2 * len;
  let r = idx % period;
  if (r < 0) r += period;
  return r < len ? r : period - 1 - r;
}

export function createUtilModule(mod: SlimCVWasmModule) {
  function convert(image: ArrayLikeInput, target: DTypeName | null, force_copy = false): NDArray {
    const arr = asNDArray(image);
    if (target === null && (arr.dtype === 'float32' || arr.dtype === 'float64')) {
      return force_copy ? arr.copy() : arr;
    }
    const resolved = target ?? 'float64';
    if (arr.dtype === resolved) {
      return force_copy ? arr.copy() : arr;
    }
    return withWasmInput(mod, arr, (ptr, dt, sh) => {
      return readOutputArray(mod, mod.util_convert(ptr, dt, sh, dtypeToCode(resolved), 0));
    });
  }

  function img_as_bool(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'bool', force_copy);
  }

  function img_as_float(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, null, force_copy);
  }

  function img_as_float32(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'float32', force_copy);
  }

  function img_as_float64(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'float64', force_copy);
  }

  function img_as_int(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'int16', force_copy);
  }

  function img_as_ubyte(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'uint8', force_copy);
  }

  function img_as_uint(image: ArrayLikeInput, force_copy = false): NDArray {
    return convert(image, 'uint16', force_copy);
  }

  function dtype_limits(
    image: ArrayLikeInput | DTypeName,
    clip_negative = false,
  ): [number | boolean, number | boolean] {
    const dt = resolveDTypeName(image);
    const lim = DTYPE_LIMITS[dt];
    if (!lim) {
      throw new Error(`Unsupported dtype for dtype_limits: ${dt}`);
    }
    return clip_negative ? [0, lim[1]] : [lim[0], lim[1]];
  }

  function invert(image: ArrayLikeInput, signed_float = false, out?: NDArray): NDArray {
    const rawInvert = mod._slimcv_invert_raw;
    if (typeof rawInvert === 'function') {
      const arr = image instanceof HeapNDArray ? image : asNDArray(image);
      const dt = arr.dtype;
      if (dt !== 'complex64' && dt !== 'complex128') {
        const res = callRawArrayOp(mod, arr, dt, arr.shape, out, (inPtr, inDt, outPtr, _outDt, _meta, inArr) =>
          rawInvert.call(mod, inPtr, inDt, inArr.size, signed_float ? 1 : 0, outPtr),
        );
        if (res !== null) return res;
      }
    }
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) => {
        return readOutputArray(mod, mod.util_invert(ptr, dt, sh, Boolean(signed_float)), out);
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function compare_images(
    image0: ArrayLikeInput,
    image1: ArrayLikeInput,
    methodOrOptions: 'diff' | 'blend' | 'checkerboard' | CompareImagesOptions = 'diff',
    n_tiles: readonly number[] = [8, 8],
  ): NDArray {
    let method: 'diff' | 'blend' | 'checkerboard' = 'diff';
    let tiles: readonly number[] = n_tiles;
    if (typeof methodOrOptions === 'object' && methodOrOptions !== null) {
      method = methodOrOptions.method ?? 'diff';
      tiles = methodOrOptions.n_tiles ?? [8, 8];
    } else if (methodOrOptions !== undefined) {
      method = methodOrOptions;
    }
    const methodCode = method === 'diff' ? 0 : method === 'blend' ? 1 : method === 'checkerboard' ? 2 : -1;
    if (methodCode === -1) {
      throw new Error('Wrong value for `method`. Must be either "diff", "blend" or "checkerboard".');
    }
    const a0 = asNDArray(image0);
    const a1 = asNDArray(image1);
    if (a0.ndim !== a1.ndim || a0.shape.some((d, i) => d !== a1.shape[i])) {
      throw new Error('Images must have the same shape.');
    }
    const gridVals = [0, 0, 0, 0, 0, 0];
    if (methodCode === 2) {
      if (a0.ndim !== 2) {
        throw new Error('Images must be 2-dimensional to be compared with the checkerboard method.');
      }
      if (tiles.length !== 2) {
        throw new Error('n_tiles must have length 2');
      }
      const shapex = a0.shape[0];
      const shapey = a0.shape[1];
      const tx = Math.trunc(Number(tiles[0]));
      const ty = Math.trunc(Number(tiles[1]));
      const stepx = tx > 0 ? Math.trunc(shapex / tx) : 0;
      const stepy = ty > 0 ? Math.trunc(shapey / ty) : 0;
      if (stepx > 0 && stepy > 0 && tx > 0 && ty > 0) {
        gridVals[0] = shapex;
        gridVals[1] = shapey;
        gridVals[2] = stepx;
        gridVals[3] = stepy;
        gridVals[4] = tx;
        gridVals[5] = ty;
      } else {
        gridVals[0] = shapex;
        gridVals[1] = shapey;
      }
    }
    try {
      return withPooledVecDouble(mod, gridVals, (gridVec) =>
        withInputBuffer(mod, a0, (p0, dt0, sh0) =>
          withInputBuffer(mod, a1, (p1, dt1, sh1) =>
            readOutputArray(mod, mod.util_compare_images(p0, dt0, sh0, p1, dt1, sh1, methodCode, gridVec)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function crop(
    ar: ArrayLikeInput,
    crop_width: number | readonly number[] | readonly (readonly number[])[],
    copy = false,
    _order: 'C' | 'F' | 'A' | 'K' = 'K',
  ): NDArray {
    const arr = asNDArray(ar);
    const ndim = arr.ndim;
    const flatPairs = new Array<number>(ndim * 2);
    let allZero = true;
    if (typeof crop_width === 'number') {
      allZero = crop_width === 0;
      for (let i = 0; i < ndim; ++i) {
        flatPairs[2 * i] = crop_width;
        flatPairs[2 * i + 1] = crop_width;
      }
    } else if (Array.isArray(crop_width) && typeof crop_width[0] === 'number') {
      const nums = crop_width as readonly number[];
      if (nums.length === 1) {
        const w = nums[0];
        allZero = w === 0;
        for (let i = 0; i < ndim; ++i) {
          flatPairs[2 * i] = w;
          flatPairs[2 * i + 1] = w;
        }
      } else if (nums.length === 2) {
        const a = nums[0];
        const b = nums[1];
        allZero = a === 0 && b === 0;
        for (let i = 0; i < ndim; ++i) {
          flatPairs[2 * i] = a;
          flatPairs[2 * i + 1] = b;
        }
      } else {
        throw new Error(`crop_width has an invalid length: ${nums.length}`);
      }
    } else if (Array.isArray(crop_width)) {
      const nested = crop_width as readonly (readonly number[])[];
      if (nested.length === 1) {
        const a = nested[0][0];
        const b = nested[0][1];
        allZero = a === 0 && b === 0;
        for (let i = 0; i < ndim; ++i) {
          flatPairs[2 * i] = a;
          flatPairs[2 * i + 1] = b;
        }
      } else if (nested.length === ndim) {
        for (let i = 0; i < ndim; ++i) {
          const a = nested[i][0];
          const b = nested[i][1];
          if (a !== 0 || b !== 0) allZero = false;
          flatPairs[2 * i] = a;
          flatPairs[2 * i + 1] = b;
        }
      } else {
        throw new Error(`crop_width has an invalid length: ${nested.length}`);
      }
    } else {
      throw new Error('Invalid crop_width');
    }

    if (!copy && allZero) {
      return arr;
    }

    try {
      return withPooledVecDouble(mod, flatPairs, (pairsVec) =>
        withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.util_crop(ptr, dt, sh, pairsVec)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function slice_along_axes(
    image: ArrayLikeInput,
    slices: readonly (readonly [number, number])[],
    axes: readonly number[] | null = null,
    copy = false,
  ): NDArray {
    const arr = asNDArray(image);
    if (slices.length === 0) {
      return copy ? arr.copy() : arr;
    }
    const flatBounds: number[] = [];
    for (const [a, b] of slices) {
      flatBounds.push(a, b);
    }
    try {
      return withPooledVecDouble(mod, flatBounds, (boundsVec) =>
        withPooledVecInt(mod, axes ?? [], (axesVec) =>
          withInputBuffer(mod, arr, (ptr, dt, sh) =>
            readOutputArray(mod, mod.util_slice_along_axes(ptr, dt, sh, boundsVec, axesVec, axes !== null && axes !== undefined)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function view_as_blocks(arr_in: ArrayLikeInput, block_shape: readonly number[]): NDArray {
    const arr = asNDArray(arr_in);
    if (!Array.isArray(block_shape)) {
      throw new TypeError('block needs to be an array/tuple');
    }
    if (block_shape.some((b) => b <= 0)) {
      throw new Error("'block_shape' elements must be strictly positive");
    }
    if (block_shape.length !== arr.ndim) {
      throw new Error("'block_shape' must have the same length as 'arr_in.shape'");
    }
    for (let i = 0; i < arr.ndim; ++i) {
      if (arr.shape[i] % block_shape[i] !== 0) {
        throw new Error("'block_shape' is not compatible with 'arr_in'");
      }
    }
    try {
      return withPooledVecDouble(mod, block_shape, (blockVec) =>
        withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.util_view_as_blocks(ptr, dt, sh, blockVec)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function view_as_windows(
    arr_in: ArrayLikeInput,
    window_shape: number | readonly number[],
    step: number | readonly number[] = 1,
  ): NDArray {
    const arr = asNDArray(arr_in);
    const winArr = typeof window_shape === 'number'
      ? Array.from({ length: arr.ndim }, () => window_shape)
      : [...window_shape];
    if (winArr.length !== arr.ndim) {
      throw new Error('`window_shape` is incompatible with `arr_in.shape`');
    }
    const stepArr = typeof step === 'number'
      ? Array.from({ length: arr.ndim }, () => step)
      : [...step];
    if (stepArr.length !== arr.ndim) {
      throw new Error('`step` is incompatible with `arr_in.shape`');
    }
    if (stepArr.some((s) => s < 1)) {
      throw new Error('`step` must be >= 1');
    }
    for (let i = 0; i < arr.ndim; ++i) {
      if (winArr[i] < 1) throw new Error('`window_shape` is too small');
      if (winArr[i] > arr.shape[i]) throw new Error('`window_shape` is too large');
    }
    try {
      return withPooledVecDouble(mod, winArr, (winVec) =>
        withPooledVecDouble(mod, stepArr, (stepVec) =>
          withInputBuffer(mod, arr, (ptr, dt, sh) =>
            readOutputArray(mod, mod.util_view_as_windows(ptr, dt, sh, winVec, stepVec)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function label_points(coords: ArrayLikeInput, output_shape: readonly number[]): NDArray {
    const arr = asNDArray(coords);
    if (arr.ndim !== 2 || arr.shape[1] !== output_shape.length) {
      throw new Error('Dimensionality of points should match the output shape');
    }
    try {
      return withPooledVecDouble(mod, output_shape, (outShapeVec) =>
        withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.util_label_points(ptr, dt, sh, outShapeVec)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function map_array(
    input_arr: ArrayLikeInput,
    input_vals: ArrayLikeInput,
    output_vals: ArrayLikeInput,
    out: NDArray | null = null,
  ): NDArray {
    const inArr = asNDArray(input_arr);
    const keyArr = asNDArray(input_vals);
    const valArr = asNDArray(output_vals);
    if (out !== null && out !== undefined) {
      if (out.ndim !== inArr.ndim || out.shape.some((d, i) => d !== inArr.shape[i])) {
        throw new Error('If out array is provided, it should have the same shape as the input array.');
      }
    }
    const targetValArr = out && out.dtype !== valArr.dtype ? valArr.astype(out.dtype) : valArr;
    let res: NDArray;
    try {
      res = withInputBuffer(mod, inArr, (pIn, dtIn, shIn) =>
        withInputBuffer(mod, keyArr, (pKey, dtKey, shKey) =>
          withInputBuffer(mod, targetValArr, (pVal, dtVal, shVal) =>
            readOutputArray(mod, mod.util_map_array(pIn, dtIn, shIn, pKey, dtKey, shKey, pVal, dtVal, shVal)),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
    if (out) {
      (out.data as any).set(res.data as any);
      return out;
    }
    return res;
  }

  function montage(
    arr_in: ArrayLikeInput,
    fillOrOptions: 'mean' | number | readonly number[] | NDArray | MontageOptions = 'mean',
    rescale_intensity = false,
    grid_shape: readonly number[] | null = null,
    padding_width = 0,
    options?: { channel_axis?: number | null },
  ): NDArray {
    let fill: 'mean' | number | readonly number[] | NDArray = 'mean';
    let rescale = rescale_intensity;
    let grid = grid_shape;
    let padding = padding_width;
    let channelAxis: number | null = options?.channel_axis ?? null;

    if (
      typeof fillOrOptions === 'object' &&
      fillOrOptions !== null &&
      !Array.isArray(fillOrOptions) &&
      !(fillOrOptions instanceof NDArray) &&
      !ArrayBuffer.isView(fillOrOptions)
    ) {
      const opts = fillOrOptions as MontageOptions;
      fill = opts.fill ?? 'mean';
      rescale = opts.rescale_intensity ?? false;
      grid = opts.grid_shape ?? null;
      padding = opts.padding_width ?? 0;
      channelAxis = opts.channel_axis ?? null;
    } else if (fillOrOptions !== undefined) {
      fill = fillOrOptions as 'mean' | number | readonly number[] | NDArray;
    }

    let arr = asNDArray(arr_in);
    if (channelAxis === null || channelAxis === undefined) {
      if (arr.ndim !== 3) {
        throw new Error('Input array has to be 3-dimensional for grayscale images, or 4-dimensional with a `channel_axis` specified.');
      }
      arr = arr.reshape(...arr.shape, 1);
    } else {
      if (arr.ndim !== 4) {
        throw new Error('Input array has to be 4-dimensional with a `channel_axis` specified.');
      }
      const normAxis = channelAxis < 0 ? arr.ndim + channelAxis : channelAxis;
      if (normAxis !== arr.ndim - 1) {
        arr = arr.moveaxis(normAxis, -1);
      }
    }

    const [nImages, nRows, nCols, nChan] = arr.shape;
    if (rescale) {
      arr = arr.copy();
      const tileStride = nRows * nCols * nChan;
      for (let imgIdx = 0; imgIdx < nImages; ++imgIdx) {
        const start = imgIdx * tileStride;
        let lo = Infinity;
        let hi = -Infinity;
        for (let k = 0; k < tileStride; ++k) {
          const v = Number((arr.data as any)[start + k]);
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        const [dtLo, dtHi] = dtype_limits(arr.dtype);
        const outLo = Number(dtLo);
        const outHi = Number(dtHi);
        if (hi > lo) {
          const scale = (outHi - outLo) / (hi - lo);
          for (let k = 0; k < tileStride; ++k) {
            const v = Number((arr.data as any)[start + k]);
            (arr.data as any)[start + k] = (v - lo) * scale + outLo;
          }
        }
      }
    }

    const [gridRows, gridCols] = grid
      ? [Math.trunc(grid[0]), Math.trunc(grid[1])]
      : [Math.ceil(Math.sqrt(nImages)), Math.ceil(Math.sqrt(nImages))];

    let fillArr: NDArray;
    if (fill === 'mean') {
      const sums = new Float64Array(nChan);
      const spatialCount = nImages * nRows * nCols;
      if (spatialCount > 0) {
        for (let i = 0; i < spatialCount; ++i) {
          for (let c = 0; c < nChan; ++c) {
            sums[c] += Number((arr.data as any)[i * nChan + c]);
          }
        }
        for (let c = 0; c < nChan; ++c) {
          sums[c] /= spatialCount;
        }
      }
      fillArr = NDArray.from(sums, [nChan]).astype(arr.dtype);
    } else if (typeof fill === 'number') {
      const vals = new Float64Array(nChan);
      vals.fill(fill);
      fillArr = NDArray.from(vals, [nChan]).astype(arr.dtype);
    } else {
      const tmp = asNDArray(Array.isArray(fill) ? [...fill] : (fill as any)).astype(arr.dtype);
      if (tmp.size === 1 && nChan > 1) {
        const vals = allocTypedArray(arr.dtype, nChan);
        (vals as any).fill((tmp.data as any)[0]);
        fillArr = new NDArray(vals, [nChan], arr.dtype);
      } else {
        fillArr = tmp.reshape(nChan);
      }
    }

    let out: NDArray;
    try {
      out = withInputBuffer(mod, arr, (pImg, dtImg, shImg) =>
        withInputBuffer(mod, fillArr, (pFill, dtFill, shFill) =>
          readOutputArray(mod, mod.util_montage(pImg, dtImg, shImg, pFill, dtFill, shFill, gridRows, gridCols, padding)),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
    if (channelAxis === null || channelAxis === undefined) {
      return out.reshape(out.shape[0], out.shape[1]);
    }
    return out;
  }

  function random_noise(
    image: ArrayLikeInput,
    modeOrOptions: string | RandomNoiseOptions = 'gaussian',
    rng: number | (() => number) | null = null,
    clip = true,
    kwargs: Record<string, any> = {},
  ): NDArray {
    let mode = 'gaussian';
    let seed = rng;
    let doClip = clip;
    let opts: Record<string, any> = { ...kwargs };
    if (typeof modeOrOptions === 'object' && modeOrOptions !== null) {
      mode = (modeOrOptions.mode ?? 'gaussian').toLowerCase();
      seed = modeOrOptions.rng ?? null;
      doClip = modeOrOptions.clip ?? true;
      opts = { ...modeOrOptions, ...opts };
    } else {
      mode = String(modeOrOptions).toLowerCase();
    }

    const srcArr = asNDArray(image);
    const unsigned = srcArr.dtype === 'uint8' || srcArr.dtype === 'uint16' || srcArr.dtype === 'uint32' || srcArr.dtype === 'bool';
    const f64 = img_as_float64(srcArr, false);
    const data = f64.data as Float64Array;
    let minVal = Infinity;
    for (let i = 0; i < data.length; ++i) {
      if (data[i] < minVal) minVal = data[i];
    }
    const low = unsigned || minVal >= 0 ? 0.0 : -1.0;
    const rand = createSeededRng(seed);

    let result: NDArray;
    if (mode === 'gaussian' || mode === 'speckle') {
      const mean = Number(opts.mean ?? 0.0);
      const variance = Number(opts.var ?? 0.01);
      if (variance < 0) throw new Error('var must be >= 0');
      const noise = sampleNormalArray(f64.size, mean, Math.sqrt(variance), rand);
      const noiseArr = new NDArray(noise, f64.shape, 'float64');
      try {
        result = withInputBuffer(mod, f64, (pImg, _dt1, sh) =>
          withInputBuffer(mod, noiseArr, (pNoise) =>
            readOutputArray(mod, mod.util_random_noise_normal(pImg, sh, pNoise, mode === 'speckle')),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    } else if (mode === 'localvar') {
      const localVarsInput = opts.local_vars;
      if (!localVarsInput) throw new Error('localvar mode requires local_vars');
      const lv = img_as_float64(localVarsInput);
      if (lv.size !== f64.size) throw new Error('local_vars shape must match image');
      const lvData = lv.data as Float64Array;
      const noise = sampleNormalArray(f64.size, 0.0, 1.0, rand);
      for (let i = 0; i < noise.length; ++i) {
        if (lvData[i] < 0) throw new Error('local_vars must be non-negative');
        noise[i] *= Math.sqrt(lvData[i]);
      }
      const noiseArr = new NDArray(noise, f64.shape, 'float64');
      try {
        result = withInputBuffer(mod, f64, (pImg, _dt1, sh) =>
          withInputBuffer(mod, noiseArr, (pNoise) =>
            readOutputArray(mod, mod.util_random_noise_normal(pImg, sh, pNoise, false)),
          ),
        );
      } catch (err) {
        throw translateWasmError(mod, err);
      }
    } else if (mode === 's&p' || mode === 'salt' || mode === 'pepper') {
      const p = Number(opts.amount ?? 0.05);
      const q = mode === 'salt' ? 1.0 : mode === 'pepper' ? 0.0 : Number(opts.salt_vs_pepper ?? 0.5);
      if (p < 0 || p > 1 || q < 0 || q > 1) {
        throw new Error('amount and salt_vs_pepper must be in [0, 1]');
      }
      const flipped = p === 0 || p === 1 ? null : Float64Array.from({ length: f64.size }, () => rand());
      const salted = q === 0 || q === 1 ? null : Float64Array.from({ length: f64.size }, () => rand());
      const runImpulse = (pImg: number, sh: any, pFlip: number, pSalt: number) =>
        readOutputArray(mod, mod.util_random_noise_impulse(pImg, sh, pFlip, p, pSalt, q, low));
      try {
        if (flipped && salted) {
          result = withInputBuffer(mod, f64, (pImg, _dt, sh) =>
            withInputBuffer(mod, new NDArray(flipped, f64.shape, 'float64'), (pFlip) =>
              withInputBuffer(mod, new NDArray(salted, f64.shape, 'float64'), (pSalt) =>
                runImpulse(pImg, sh, pFlip, pSalt),
              ),
            ),
          );
        } else if (flipped) {
          result = withInputBuffer(mod, f64, (pImg, _dt, sh) =>
            withInputBuffer(mod, new NDArray(flipped, f64.shape, 'float64'), (pFlip) =>
              runImpulse(pImg, sh, pFlip, 0),
            ),
          );
        } else if (salted) {
          result = withInputBuffer(mod, f64, (pImg, _dt, sh) =>
            withInputBuffer(mod, new NDArray(salted, f64.shape, 'float64'), (pSalt) =>
              runImpulse(pImg, sh, 0, pSalt),
            ),
          );
        } else {
          result = withInputBuffer(mod, f64, (pImg, _dt, sh) => runImpulse(pImg, sh, 0, 0));
        }
      } catch (err) {
        throw translateWasmError(mod, err);
      }
      return result;
    } else if (mode === 'poisson') {
      const uniq = new Set<number>();
      for (let i = 0; i < data.length; ++i) uniq.add(data[i]);
      const vals = Math.pow(2, Math.ceil(Math.log2(Math.max(2, uniq.size))));
      const out = new Float64Array(data.length);
      for (let i = 0; i < data.length; ++i) {
        const v = data[i];
        const lam = Math.abs(v) * vals;
        const p = samplePoisson(lam, rand) / vals;
        out[i] = v < 0 ? -p : p;
      }
      result = new NDArray(out, f64.shape, 'float64');
    } else {
      throw new Error(`Unsupported random_noise mode: ${mode}`);
    }

    if (doClip) {
      const outData = result.data as Float64Array;
      for (let i = 0; i < outData.length; ++i) {
        if (outData[i] < low) outData[i] = low;
        else if (outData[i] > 1.0) outData[i] = 1.0;
      }
    }
    return result;
  }

  function regular_grid(ar_shape: readonly number[], n_points: number): GridSlice[] {
    try {
      return withPooledVecDouble(mod, ar_shape, (shVec) => {
        const rawVec = mod.util_regular_grid(shVec, n_points);
        try {
          const out: GridSlice[] = [];
          const n = rawVec.size();
          for (let i = 0; i + 2 < n; i += 3) {
            const isStrided = rawVec.get(i) !== 0;
            if (!isStrided) {
              out.push({ start: null, stop: null, step: null });
            } else {
              out.push({ start: rawVec.get(i + 1), stop: null, step: rawVec.get(i + 2) });
            }
          }
          return out;
        } finally {
          rawVec.delete();
        }
      });
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function regular_seeds(
    ar_shape: readonly number[],
    n_points: number,
    dtype: DTypeName | 'int' = 'int32',
  ): NDArray {
    const dt: DTypeName = dtype === 'int' ? 'int32' : dtype;
    try {
      return withPooledVecDouble(mod, ar_shape, (shVec) =>
        readOutputArray(mod, mod.util_regular_seeds(shVec, n_points, dtypeToCode(dt))),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function unique_rows(ar: ArrayLikeInput): NDArray {
    const arr = asNDArray(ar);
    if (arr.ndim !== 2) {
      throw new Error(`unique_rows() only makes sense for 2D arrays, got ${arr.ndim}`);
    }
    return withWasmInput(mod, arr, (ptr, dt, sh) =>
      readOutputArray(mod, mod.util_unique_rows(ptr, dt, sh)),
    );
  }

  function lookfor(what: string): string {
    const words = String(what).toLowerCase().split(/\s+/).filter(Boolean);
    if (words.length === 0) return '';
    const [first, ...rest] = words;
    const hits: Array<[number, string]> = [];
    for (const entry of LOOKFOR_INDEX) {
      const normalized = `${entry.name.toLowerCase()} ${entry.doc}`;
      if (normalized.includes(first) && rest.every((w) => normalized.includes(w))) {
        let score = -entry.name.length * 5 - (entry.name.split('.').length - 1) * 10 + 1000;
        for (const w of words) {
          if (entry.summary.toLowerCase().includes(w)) score += 200;
          if (entry.name.toLowerCase().includes(w)) score += 30;
        }
        hits.push([score, `${entry.name}\n    ${entry.summary}`]);
      }
    }
    hits.sort((a, b) => b[0] - a[0]);
    const heading = `Search results for '${words.join(' ')}'`;
    const lines = [heading, '-'.repeat(heading.length)];
    if (hits.length === 0) {
      lines.push('Nothing found.');
    } else {
      for (const [, summary] of hits) lines.push(summary);
    }
    const output = lines.join('\n');
    console.log(output);
    return output;
  }

  function apply_parallel(
    fn: (block: NDArray, ...args: any[]) => ArrayLikeInput,
    array: ArrayLikeInput,
    chunks: number | readonly number[] | readonly (readonly number[])[] | null = null,
    depth: number | readonly number[] = 0,
    mode: BorderMode | 'symmetric' | null = null,
    extra_arguments: readonly any[] = [],
    extra_keywords: Record<string, any> | null = null,
    options?: ApplyParallelOptions,
  ): NDArray {
    let chunkSpec = chunks;
    let depthSpec = depth;
    let borderMode = mode;
    let extraArgs = extra_arguments;
    let extraKw = extra_keywords;
    let outDtype = options?.dtype ?? null;
    let channelAxis = options?.channel_axis ?? null;

    if (
      typeof chunks === 'object' &&
      chunks !== null &&
      !Array.isArray(chunks)
    ) {
      const opts = chunks as ApplyParallelOptions;
      chunkSpec = opts.chunks ?? null;
      depthSpec = opts.depth ?? 0;
      borderMode = opts.mode ?? null;
      extraArgs = opts.extra_arguments ?? [];
      extraKw = opts.extra_keywords ?? null;
      outDtype = opts.dtype ?? null;
      channelAxis = opts.channel_axis ?? null;
    }

    const arr = asNDArray(array);
    const ndim = arr.ndim;
    const normChannelAxis = channelAxis !== null && channelAxis !== undefined
      ? ((channelAxis % ndim) + ndim) % ndim
      : null;

    let chunkSizes: number[][];
    if (chunkSpec === null || chunkSpec === undefined) {
      const workers = Math.max(1, mod.getNumThreads?.() ?? 4);
      if (normChannelAxis === null) {
        chunkSizes = defaultChunks(arr.shape, workers);
      } else {
        const spatialShape = arr.shape.filter((_, idx) => idx !== normChannelAxis);
        const spatialChunks = defaultChunks(spatialShape, workers);
        chunkSizes = [
          ...spatialChunks.slice(0, normChannelAxis),
          [arr.shape[normChannelAxis]],
          ...spatialChunks.slice(normChannelAxis),
        ];
      }
    } else if (typeof chunkSpec === 'number') {
      chunkSizes = arr.shape.map((len, ax) => {
        if (ax === normChannelAxis) return [len];
        const parts: number[] = [];
        let rem = len;
        while (rem > 0) {
          const take = Math.min(rem, chunkSpec);
          parts.push(take);
          rem -= take;
        }
        return parts;
      });
    } else if (Array.isArray(chunkSpec) && typeof chunkSpec[0] === 'number') {
      const cNums = [...(chunkSpec as readonly number[])];
      if (normChannelAxis !== null && cNums.length === ndim - 1) {
        cNums.splice(normChannelAxis, 0, arr.shape[normChannelAxis]);
      }
      chunkSizes = arr.shape.map((len, ax) => {
        const sz = cNums[ax];
        const parts: number[] = [];
        let rem = len;
        while (rem > 0) {
          const take = Math.min(rem, sz);
          parts.push(take);
          rem -= take;
        }
        return parts;
      });
    } else {
      chunkSizes = (chunkSpec as readonly (readonly number[])[]).map((p) => [...p]);
    }

    let depthPerAxis: number[];
    if (typeof depthSpec === 'number') {
      depthPerAxis = Array.from({ length: ndim }, (_, ax) => (ax === normChannelAxis ? 0 : depthSpec));
    } else {
      depthPerAxis = [...depthSpec];
      if (normChannelAxis !== null && depthPerAxis.length === ndim - 1) {
        depthPerAxis.splice(normChannelAxis, 0, 0);
      }
    }
    const resolvedMode = borderMode ?? 'reflect';

    const chunkStarts: number[][] = chunkSizes.map((axisChunks) => {
      const starts: number[] = [];
      let pos = 0;
      for (const sz of axisChunks) {
        starts.push(pos);
        pos += sz;
      }
      return starts;
    });

    const totalTiles = chunkSizes.reduce((acc, axisChunks) => acc * axisChunks.length, 1);
    let outputArr: NDArray | null = null;
    const multiCoord = new Array<number>(ndim).fill(0);

    for (let tileIdx = 0; tileIdx < totalTiles; ++tileIdx) {
      let rem = tileIdx;
      for (let d = ndim - 1; d >= 0; --d) {
        const nChunks = chunkSizes[d].length;
        multiCoord[d] = rem % nChunks;
        rem = Math.floor(rem / nChunks);
      }

      const paddedShape = new Array<number>(ndim);
      const coreShape = new Array<number>(ndim);
      const coreStarts = new Array<number>(ndim);
      for (let d = 0; d < ndim; ++d) {
        const cLen = chunkSizes[d][multiCoord[d]];
        coreStarts[d] = chunkStarts[d][multiCoord[d]];
        coreShape[d] = cLen;
        paddedShape[d] = cLen + 2 * depthPerAxis[d];
      }

      const tileSize = paddedShape.reduce((a, b) => a * b, 1);
      const tileBuf = allocTypedArray(arr.dtype, tileSize);
      const tileCoord = new Array<number>(ndim).fill(0);
      for (let i = 0; i < tileSize; ++i) {
        let outsideConst = false;
        let srcOff = 0;
        for (let d = 0; d < ndim; ++d) {
          const globalIdx = coreStarts[d] - depthPerAxis[d] + tileCoord[d];
          if (resolvedMode === 'constant' && (globalIdx < 0 || globalIdx >= arr.shape[d])) {
            outsideConst = true;
            break;
          }
          const clamped = reflectCoord(globalIdx, arr.shape[d], resolvedMode);
          srcOff += clamped * arr.strides[d];
        }
        (tileBuf as any)[i] = outsideConst ? 0 : (arr.data as any)[srcOff];
        for (let d = ndim - 1; d >= 0; --d) {
          if (++tileCoord[d] < paddedShape[d]) break;
          tileCoord[d] = 0;
        }
      }

      const tileND = new NDArray(tileBuf, paddedShape, arr.dtype);
      const callArgs = [...extraArgs];
      if (extraKw && Object.keys(extraKw).length > 0) {
        callArgs.push(extraKw);
      }
      let tileOut = asNDArray(fn(tileND, ...callArgs));
      if (outDtype && tileOut.dtype !== outDtype) {
        tileOut = tileOut.astype(outDtype);
      }
      if (!outputArr) {
        outputArr = NDArray.zeros(arr.shape, outDtype ?? tileOut.dtype);
      }

      // Copy interior [depth, depth + coreShape) into outputArr at coreStarts
      const coreCount = coreShape.reduce((a, b) => a * b, 1);
      const cCoord = new Array<number>(ndim).fill(0);
      for (let i = 0; i < coreCount; ++i) {
        let srcOff = 0;
        let dstOff = 0;
        for (let d = 0; d < ndim; ++d) {
          srcOff += (cCoord[d] + depthPerAxis[d]) * tileOut.strides[d];
          dstOff += (coreStarts[d] + cCoord[d]) * outputArr.strides[d];
        }
        (outputArr.data as any)[dstOff] = (tileOut.data as any)[srcOff];
        for (let d = ndim - 1; d >= 0; --d) {
          if (++cCoord[d] < coreShape[d]) break;
          cCoord[d] = 0;
        }
      }
    }

    return outputArr ?? NDArray.zeros(arr.shape, outDtype ?? arr.dtype);
  }

  return {
    FailedEstimationAccessError,
    PendingSkimage2Change,
    apply_parallel,
    compare_images,
    crop,
    dtype_limits,
    img_as_bool,
    img_as_float,
    img_as_float32,
    img_as_float64,
    img_as_int,
    img_as_ubyte,
    img_as_uint,
    invert,
    label_points,
    lookfor,
    map_array,
    montage,
    random_noise,
    regular_grid,
    regular_seeds,
    slice_along_axes,
    unique_rows,
    view_as_blocks,
    view_as_windows,
  };
}
