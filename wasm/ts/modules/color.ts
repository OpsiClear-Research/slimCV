import { isOptionsObject } from '../helpers.js';
import {
  NDArray,
  NDArrayInput,
  allocTypedArray,
  asNDArray,
  callRawArrayOp,
  readOutputArray,
  toVecDouble,
  translateWasmError,
  withInputBuffer,
  withOptionalInputBuffer,
} from '../ndarray.js';
import { AnyTypedArray, DTypeName, SlimCVWasmModule } from '../types.js';

export type ArrayInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];
export type DemosaicMethod = 'malvar' | 'ahd' | 'rcd';

export interface DemosaicBayerOptions {
  pattern?: string;
  method?: DemosaicMethod | string;
}

export interface TransferColorOtOptions {
  n_projections?: number;
  iterations?: number;
  seed?: number;
}

export interface CorrectVignettingOptions {
  k1?: number;
  k2?: number;
  k3?: number;
  center?: readonly [number, number] | readonly number[] | NDArrayInput | null;
  inv?: boolean;
}

export interface CorrectChromaticAberrationOptions {
  red_scale?: number;
  blue_scale?: number;
  center?: readonly [number, number] | readonly number[] | NDArrayInput | null;
}

type WasmExt = SlimCVWasmModule & {
  color_demosaic_bayer(
    ptr: number,
    dt: number,
    sh: any,
    patternStr: string,
    methodStr: string,
  ): any;
  color_transfer_color_ot(
    srcPtr: number,
    srcDt: number,
    srcSh: any,
    tgtPtr: number,
    tgtDt: number,
    tgtSh: any,
    nProjections: number,
    iterations: number,
    seed: number,
  ): any;
  color_correct_vignetting(
    imgPtr: number,
    imgDt: number,
    imgSh: any,
    k1: number,
    k2: number,
    k3: number,
    hasCenter: boolean,
    cx: number,
    cy: number,
    inv: boolean,
  ): any;
  color_correct_chromatic_aberration(
    imgPtr: number,
    imgDt: number,
    imgSh: any,
    redScale: number,
    blueScale: number,
    hasCenter: boolean,
    cx: number,
    cy: number,
  ): any;
};

export interface ChannelAxisOptions {
  channel_axis?: number;
  channelAxis?: number;
}

export interface CieOptions extends ChannelAxisOptions {
  illuminant?: string;
  observer?: string;
}

export interface TristimulusOptions {
  illuminant: string;
  observer: string;
  dtype?: DTypeName;
}

export interface Label2RgbOptions extends ChannelAxisOptions {
  image?: ArrayInput | null;
  colors?: Array<string | readonly number[]> | NDArray | null;
  alpha?: number;
  bg_label?: number;
  bg_color?: string | readonly number[] | null;
  image_alpha?: number;
  kind?: 'overlay' | 'avg';
  saturation?: number;
}

const ILLUMINANTS: Record<string, Record<string, readonly [number, number, number]>> = {
  A: {
    '10': [1.111420406956693, 1, 0.3519978321919493],
    '2': [1.098466069456375, 1, 0.3558228003436005],
    R: [1.098466069456375, 1, 0.3558228003436005],
  },
  B: {
    '10': [0.9917777147717607, 1, 0.8434930535866175],
    '2': [0.9909274480248003, 1, 0.8531327322886154],
    R: [0.9909274480248003, 1, 0.8531327322886154],
  },
  C: {
    '10': [0.9728569189782166, 1, 1.1614480488951577],
    '2': [0.980705971659919, 1, 1.1822494939271255],
    R: [0.980705971659919, 1, 1.1822494939271255],
  },
  D50: {
    '10': [0.9672062750333777, 1, 0.8142801513128616],
    '2': [0.9642119944211994, 1, 0.8251882845188288],
    R: [0.9639501491621826, 1, 0.8241280285499208],
  },
  D55: {
    '10': [0.9579665682254781, 1, 0.9092525159847462],
    '2': [0.956797052643698, 1, 0.9214805860173273],
    R: [0.9565317453467969, 1, 0.9202554587037198],
  },
  D65: {
    '10': [0.94809667673716, 1, 1.0730513595166162],
    '2': [0.95047, 1.0, 1.08883],
    R: [0.9532057125493769, 1, 1.0853843816469158],
  },
  D75: {
    '10': [0.9441713925645873, 1, 1.2064272211720228],
    '2': [0.9497220898840717, 1, 1.226393520724154],
    R: [0.9497220898840717, 1, 1.226393520724154],
  },
  E: {
    '10': [1.0, 1.0, 1.0],
    '2': [1.0, 1.0, 1.0],
    R: [1.0, 1.0, 1.0],
  },
};

const HED_FROM_RGB = [
  [1.8779827368521356, -1.0076786862855642, -0.5561158181996246],
  [-0.06590806222356334, 1.1347303724996625, -0.13552179862837116],
  [-0.6019073634392891, -0.4804141884970579, 1.5735880719641926],
];

const RGB_FROM_HED = [
  [0.65, 0.7, 0.29],
  [0.07, 0.99, 0.11],
  [0.27, 0.57, 0.78],
];

const RGB_COLORS: Record<string, readonly [number, number, number]> = {
  aliceblue: [0.941, 0.973, 1],
  antiquewhite: [0.98, 0.922, 0.843],
  aqua: [0, 1, 1],
  aquamarine: [0.498, 1, 0.831],
  azure: [0.941, 1, 1],
  beige: [0.961, 0.961, 0.863],
  bisque: [1, 0.894, 0.769],
  black: [0, 0, 0],
  blanchedalmond: [1, 0.922, 0.804],
  blue: [0, 0, 1],
  blueviolet: [0.541, 0.169, 0.886],
  brown: [0.647, 0.165, 0.165],
  burlywood: [0.871, 0.722, 0.529],
  cadetblue: [0.373, 0.62, 0.627],
  chartreuse: [0.498, 1, 0],
  chocolate: [0.824, 0.412, 0.118],
  coral: [1, 0.498, 0.314],
  cornflowerblue: [0.392, 0.584, 0.929],
  cornsilk: [1, 0.973, 0.863],
  crimson: [0.863, 0.0784, 0.235],
  cyan: [0, 1, 1],
  darkblue: [0, 0, 0.545],
  darkcyan: [0, 0.545, 0.545],
  darkgoldenrod: [0.722, 0.525, 0.0431],
  darkgray: [0.663, 0.663, 0.663],
  darkgreen: [0, 0.392, 0],
  darkgrey: [0.663, 0.663, 0.663],
  darkkhaki: [0.741, 0.718, 0.42],
  darkmagenta: [0.545, 0, 0.545],
  darkolivegreen: [0.333, 0.42, 0.184],
  darkorange: [1, 0.549, 0],
  darkorchid: [0.6, 0.196, 0.8],
  darkred: [0.545, 0, 0],
  darksalmon: [0.914, 0.588, 0.478],
  darkseagreen: [0.561, 0.737, 0.561],
  darkslateblue: [0.282, 0.239, 0.545],
  darkslategray: [0.184, 0.31, 0.31],
  darkslategrey: [0.184, 0.31, 0.31],
  darkturquoise: [0, 0.808, 0.82],
  darkviolet: [0.58, 0, 0.827],
  deeppink: [1, 0.0784, 0.576],
  deepskyblue: [0, 0.749, 1],
  dimgray: [0.412, 0.412, 0.412],
  dimgrey: [0.412, 0.412, 0.412],
  dodgerblue: [0.118, 0.565, 1],
  firebrick: [0.698, 0.133, 0.133],
  floralwhite: [1, 0.98, 0.941],
  forestgreen: [0.133, 0.545, 0.133],
  fuchsia: [1, 0, 1],
  gainsboro: [0.863, 0.863, 0.863],
  ghostwhite: [0.973, 0.973, 1],
  gold: [1, 0.843, 0],
  goldenrod: [0.855, 0.647, 0.125],
  gray: [0.502, 0.502, 0.502],
  green: [0, 0.502, 0],
  greenyellow: [0.678, 1, 0.184],
  grey: [0.502, 0.502, 0.502],
  honeydew: [0.941, 1, 0.941],
  hotpink: [1, 0.412, 0.706],
  indianred: [0.804, 0.361, 0.361],
  indigo: [0.294, 0, 0.51],
  ivory: [1, 1, 0.941],
  khaki: [0.941, 0.902, 0.549],
  lavender: [0.902, 0.902, 0.98],
  lavenderblush: [1, 0.941, 0.961],
  lawngreen: [0.486, 0.988, 0],
  lemonchiffon: [1, 0.98, 0.804],
  lightblue: [0.678, 0.847, 0.902],
  lightcoral: [0.941, 0.502, 0.502],
  lightcyan: [0.878, 1, 1],
  lightgoldenrodyellow: [0.98, 0.98, 0.824],
  lightgray: [0.827, 0.827, 0.827],
  lightgreen: [0.565, 0.933, 0.565],
  lightgrey: [0.827, 0.827, 0.827],
  lightpink: [1, 0.714, 0.757],
  lightsalmon: [1, 0.627, 0.478],
  lightseagreen: [0.125, 0.698, 0.667],
  lightskyblue: [0.529, 0.808, 0.98],
  lightslategray: [0.467, 0.533, 0.6],
  lightslategrey: [0.467, 0.533, 0.6],
  lightsteelblue: [0.69, 0.769, 0.871],
  lightyellow: [1, 1, 0.878],
  lime: [0, 1, 0],
  limegreen: [0.196, 0.804, 0.196],
  linen: [0.98, 0.941, 0.902],
  magenta: [1, 0, 1],
  maroon: [0.502, 0, 0],
  mediumaquamarine: [0.4, 0.804, 0.667],
  mediumblue: [0, 0, 0.804],
  mediumorchid: [0.729, 0.333, 0.827],
  mediumpurple: [0.576, 0.439, 0.859],
  mediumseagreen: [0.235, 0.702, 0.443],
  mediumslateblue: [0.482, 0.408, 0.933],
  mediumspringgreen: [0, 0.98, 0.604],
  mediumturquoise: [0.282, 0.82, 0.8],
  mediumvioletred: [0.78, 0.0824, 0.522],
  midnightblue: [0.098, 0.098, 0.439],
  mintcream: [0.961, 1, 0.98],
  mistyrose: [1, 0.894, 0.882],
  moccasin: [1, 0.894, 0.71],
  navajowhite: [1, 0.871, 0.678],
  navy: [0, 0, 0.502],
  oldlace: [0.992, 0.961, 0.902],
  olive: [0.502, 0.502, 0],
  olivedrab: [0.42, 0.557, 0.137],
  orange: [1, 0.647, 0],
  orangered: [1, 0.271, 0],
  orchid: [0.855, 0.439, 0.839],
  palegoldenrod: [0.933, 0.91, 0.667],
  palegreen: [0.596, 0.984, 0.596],
  palevioletred: [0.686, 0.933, 0.933],
  papayawhip: [1, 0.937, 0.835],
  peachpuff: [1, 0.855, 0.725],
  peru: [0.804, 0.522, 0.247],
  pink: [1, 0.753, 0.796],
  plum: [0.867, 0.627, 0.867],
  powderblue: [0.69, 0.878, 0.902],
  purple: [0.502, 0, 0.502],
  red: [1, 0, 0],
  rosybrown: [0.737, 0.561, 0.561],
  royalblue: [0.255, 0.412, 0.882],
  saddlebrown: [0.545, 0.271, 0.0745],
  salmon: [0.98, 0.502, 0.447],
  sandybrown: [0.98, 0.643, 0.376],
  seagreen: [0.18, 0.545, 0.341],
  seashell: [1, 0.961, 0.933],
  sienna: [0.627, 0.322, 0.176],
  silver: [0.753, 0.753, 0.753],
  skyblue: [0.529, 0.808, 0.922],
  slateblue: [0.416, 0.353, 0.804],
  slategray: [0.439, 0.502, 0.565],
  slategrey: [0.439, 0.502, 0.565],
  snow: [1, 0.98, 0.98],
  springgreen: [0, 1, 0.498],
  steelblue: [0.275, 0.51, 0.706],
  tan: [0.824, 0.706, 0.549],
  teal: [0, 0.502, 0.502],
  thistle: [0.847, 0.749, 0.847],
  tomato: [1, 0.388, 0.278],
  turquoise: [0.251, 0.878, 0.816],
  violet: [0.933, 0.51, 0.933],
  wheat: [0.961, 0.871, 0.702],
  white: [1, 1, 1],
  whitesmoke: [0.961, 0.961, 0.961],
  yellow: [1, 1, 0],
  yellowgreen: [0.604, 0.804, 0.196],
};

const LABEL_DEFAULT_COLORS = [
  'red',
  'blue',
  'yellow',
  'magenta',
  'green',
  'indigo',
  'darkorange',
  'cyan',
  'pink',
  'yellowgreen',
];

const enum ColorTransformId {
  rgb2yuv = 0,
  yuv2rgb = 1,
  rgb2yiq = 2,
  yiq2rgb = 3,
  rgb2ypbpr = 4,
  ypbpr2rgb = 5,
  rgb2ycbcr = 6,
  ycbcr2rgb = 7,
  rgb2ydbdr = 8,
  ydbdr2rgb = 9,
  rgb2rgbcie = 10,
  rgbcie2rgb = 11,
  rgb2xyz = 12,
  xyz2rgb = 13,
}

const enum PerceptualTransformId {
  rgb2hsv = 0,
  hsv2rgb = 1,
  xyz2lab = 2,
  lab2xyz = 3,
  rgb2lab = 4,
  lab2rgb = 5,
  lab2lch = 6,
  lch2lab = 7,
  xyz2luv = 8,
  luv2xyz = 9,
  rgb2luv = 10,
  luv2rgb = 11,
}

function resolveChannelAxis(opt?: ChannelAxisOptions | number, ndim = 0): number {
  let axis = typeof opt === 'number' ? opt : (opt?.channel_axis ?? opt?.channelAxis ?? -1);
  if (ndim > 0) {
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) {
      throw new RangeError(`channel_axis ${axis} is out of bounds for array of dimension ${ndim}`);
    }
  }
  return axis;
}

function moveChannelLast(input: ArrayInput, opt?: ChannelAxisOptions | number): { arr: NDArray; axis: number } {
  const raw = asNDArray(input);
  if (raw.ndim === 0) {
    throw new Error('Expected at least 1D array with channel axis');
  }
  const axis = resolveChannelAxis(opt, raw.ndim);
  const arr = axis === raw.ndim - 1 ? raw : raw.moveaxis(axis, -1);
  return { arr, axis };
}

function dtypeUpperLimit(dt: DTypeName): number | bigint {
  switch (dt) {
    case 'bool': return 1;
    case 'uint8': return 255;
    case 'int8': return 127;
    case 'uint16': return 65535;
    case 'int16': return 32767;
    case 'uint32': return 4294967295;
    case 'int32': return 2147483647;
    case 'uint64': return 18446744073709551615n;
    case 'int64': return 9223372036854775807n;
    case 'float32':
    case 'float64': return 1.0;
    default:
      throw new Error(`Unsupported dtype for dtype_limits: ${dt}`);
  }
}

function sliceFirst3Channels(arr: NDArray): NDArray {
  const ch = arr.shape[arr.ndim - 1];
  if (ch < 3) {
    throw new Error(`not enough values to unpack (expected 3, got ${ch})`);
  }
  if (ch === 3) return arr;
  const outShape = [...arr.shape];
  outShape[outShape.length - 1] = 3;
  const pixels = arr.size / ch;
  const outBuf = allocTypedArray(arr.dtype, pixels * 3);
  for (let i = 0; i < pixels; ++i) {
    (outBuf as any)[3 * i] = (arr.data as any)[ch * i];
    (outBuf as any)[3 * i + 1] = (arr.data as any)[ch * i + 1];
    (outBuf as any)[3 * i + 2] = (arr.data as any)[ch * i + 2];
  }
  return new NDArray(outBuf, outShape, arr.dtype);
}

function broadcastLastAxis3(aIn: NDArray, bIn: NDArray): [NDArray, NDArray] {
  const sa = aIn.shape.slice(0, -1);
  const sb = bIn.shape.slice(0, -1);
  const nd = Math.max(sa.length, sb.length);
  const targetSpatial = new Array<number>(nd);
  const padA = nd - sa.length;
  const padB = nd - sb.length;
  for (let i = 0; i < nd; ++i) {
    const da = i < padA ? 1 : sa[i - padA];
    const db = i < padB ? 1 : sb[i - padB];
    if (da !== db && da !== 1 && db !== 1) {
      throw new Error(`operands could not be broadcast together with shapes [${sa.join(',')}] [${sb.join(',')}]`);
    }
    targetSpatial[i] = Math.max(da, db);
  }
  const targetShape = [...targetSpatial, 3];

  const expand = (src: NDArray, srcSpatial: number[]): NDArray => {
    if (srcSpatial.length === targetSpatial.length && srcSpatial.every((d, i) => d === targetSpatial[i])) {
      return src;
    }
    const pad = targetSpatial.length - srcSpatial.length;
    const srcStrides = new Array<number>(targetSpatial.length);
    let stride = 3;
    for (let i = srcSpatial.length - 1; i >= 0; --i) {
      srcStrides[i + pad] = srcSpatial[i] === 1 ? 0 : stride;
      stride *= srcSpatial[i];
    }
    for (let i = 0; i < pad; ++i) srcStrides[i] = 0;
    const pixels = targetSpatial.reduce((p, d) => p * d, 1);
    const outBuf = allocTypedArray(src.dtype, pixels * 3);
    const outStrides = new Array<number>(targetSpatial.length);
    let os = 1;
    for (let i = targetSpatial.length - 1; i >= 0; --i) {
      outStrides[i] = os;
      os *= targetSpatial[i];
    }
    for (let p = 0; p < pixels; ++p) {
      let rem = p;
      let srcOff = 0;
      for (let d = 0; d < targetSpatial.length; ++d) {
        const coord = Math.floor(rem / outStrides[d]);
        rem -= coord * outStrides[d];
        srcOff += coord * srcStrides[d];
      }
      (outBuf as any)[3 * p] = (src.data as any)[srcOff];
      (outBuf as any)[3 * p + 1] = (src.data as any)[srcOff + 1];
      (outBuf as any)[3 * p + 2] = (src.data as any)[srcOff + 2];
    }
    return new NDArray(outBuf, targetShape, src.dtype);
  };

  return [expand(aIn, sa), expand(bIn, sb)];
}

function resolveColorVector(c: string | readonly number[]): [number, number, number] {
  if (typeof c === 'string') {
    const rgb = RGB_COLORS[c];
    if (!rgb) {
      throw new Error(`Unknown color name: ${c}`);
    }
    return [rgb[0], rgb[1], rgb[2]];
  }
  if (c.length < 3) {
    throw new Error('Color specification must have 3 elements');
  }
  const r = Number(c[0]);
  const g = Number(c[1]);
  const b = Number(c[2]);
  if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
    throw new Error('Color specification must contain finite numbers');
  }
  return [r, g, b];
}

function parseOptionalCenter(
  center: readonly [number, number] | readonly number[] | NDArrayInput | null | undefined,
): { hasCenter: boolean; cx: number; cy: number } {
  if (center === null || center === undefined) {
    return { hasCenter: false, cx: 0.0, cy: 0.0 };
  }
  const arr = asNDArray(center as NDArrayInput);
  if (arr.size !== 2 || arr.ndim > 2) {
    throw new RangeError('center must contain exactly 2 coordinates (cx, cy)');
  }
  const cx = Number((arr.data as any)[0]);
  const cy = Number((arr.data as any)[1]);
  if (!Number.isFinite(cx) || !Number.isFinite(cy)) {
    throw new RangeError('center coordinates must be finite');
  }
  return { hasCenter: true, cx, cy };
}

export function createColorModule(mod: SlimCVWasmModule) {
  const ext = mod as WasmExt;
  function xyz_tristimulus_values(
    optsOrIlluminant: TristimulusOptions | string,
    observerArg?: string,
    dtypeArg?: DTypeName,
  ): NDArray {
    let illuminant: string;
    let observer: string;
    let dtype: DTypeName = 'float64';
    if (typeof optsOrIlluminant === 'string') {
      illuminant = optsOrIlluminant;
      observer = observerArg ?? '2';
      dtype = dtypeArg ?? 'float64';
    } else {
      illuminant = optsOrIlluminant.illuminant;
      observer = optsOrIlluminant.observer;
      dtype = optsOrIlluminant.dtype ?? 'float64';
    }
    const illKey = illuminant.toUpperCase();
    const obsKey = observer.toUpperCase();
    const row = ILLUMINANTS[illKey]?.[obsKey];
    if (!row) {
      throw new Error(`Unknown illuminant/observer combination (\`${illKey}\`, \`${obsKey}\`)`);
    }
    const out = allocTypedArray(dtype, 3);
    for (let i = 0; i < 3; ++i) {
      if (dtype === 'uint64' || dtype === 'int64') {
        (out as BigInt64Array | BigUint64Array)[i] = BigInt(Math.trunc(row[i]));
      } else {
        (out as any)[i] = row[i];
      }
    }
    return new NDArray(out, [3], dtype);
  }

  function runColorTransform(input: ArrayInput, id: ColorTransformId, opt?: ChannelAxisOptions): NDArray {
    const { arr, axis } = moveChannelLast(input, opt);
    try {
      const out = withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(mod, mod.color_transform(ptr, dt, sh, id)),
      );
      return axis === arr.ndim - 1 ? out : out.moveaxis(-1, axis);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function runPerceptual(
    input: ArrayInput,
    id: PerceptualTransformId,
    illuminant = 'D65',
    observer = '2',
    channelAxis: ChannelAxisOptions | number = -1,
    useWhite = false,
  ): NDArray {
    const { arr, axis } = moveChannelLast(input, channelAxis);
    let w0 = 1.0, w1 = 1.0, w2 = 1.0;
    if (useWhite) {
      const illKey = illuminant.toUpperCase();
      const obsKey = observer.toUpperCase();
      const row = ILLUMINANTS[illKey]?.[obsKey];
      if (!row) {
        throw new Error(`Unknown illuminant/observer combination (\`${illKey}\`, \`${obsKey}\`)`);
      }
      w0 = row[0];
      w1 = row[1];
      w2 = row[2];
    }
    try {
      const out = withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(mod, mod.color_perceptual(ptr, dt, sh, id, w0, w1, w2)),
      );
      return axis === arr.ndim - 1 ? out : out.moveaxis(-1, axis);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function resolveCieArgs(
    optOrIll?: string | CieOptions,
    obsArg?: string,
    extraOpts?: ChannelAxisOptions,
  ): { illuminant: string; observer: string; channelAxis: number } {
    if (typeof optOrIll === 'object' && optOrIll !== null) {
      return {
        illuminant: optOrIll.illuminant ?? 'D65',
        observer: optOrIll.observer ?? '2',
        channelAxis: optOrIll.channel_axis ?? optOrIll.channelAxis ?? -1,
      };
    }
    return {
      illuminant: optOrIll ?? 'D65',
      observer: obsArg ?? '2',
      channelAxis: extraOpts?.channel_axis ?? extraOpts?.channelAxis ?? -1,
    };
  }

  function runStain(
    input: ArrayInput,
    convMatrix: ArrayInput,
    combine: boolean,
    opt?: ChannelAxisOptions,
  ): NDArray {
    const { arr, axis } = moveChannelLast(input, opt);
    const mat = asNDArray(convMatrix, undefined, 'float64');
    if (mat.ndim !== 2 || mat.shape[0] !== 3) {
      throw new Error('conv_matrix must have shape (3, out_channels)');
    }
    const outCh = mat.shape[1];
    // Transpose (3, outCh) -> output-major (outCh, 3)
    const weights: number[] = new Array(outCh * 3);
    for (let j = 0; j < outCh; ++j) {
      for (let i = 0; i < 3; ++i) {
        weights[3 * j + i] = Number((mat.data as Float64Array)[i * outCh + j]);
      }
    }
    try {
      const wVec = toVecDouble(mod, weights);
      try {
        const out = withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.color_stain_transform(ptr, dt, sh, wVec, outCh, combine)),
        );
        return axis === arr.ndim - 1 ? out : out.moveaxis(-1, axis);
      } finally {
        wVec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function rgb2gray(rgb: ArrayInput, options?: ChannelAxisOptions): NDArray {
    const { arr } = moveChannelLast(rgb, options);
    const rawRgb2Gray = mod._slimcv_rgb2gray_2d_raw;
    if (
      typeof rawRgb2Gray === 'function' &&
      arr.ndim === 3 &&
      arr.shape[2] === 3 &&
      (arr.dtype === 'uint8' || arr.dtype === 'float32' || arr.dtype === 'float64')
    ) {
      const outDt: DTypeName = arr.dtype === 'float32' ? 'float32' : 'float64';
      const outShape = [arr.shape[0], arr.shape[1]];
      const res = callRawArrayOp(mod, arr, outDt, outShape, null, (inPtr, inDt, outPtr) =>
        rawRgb2Gray.call(mod, inPtr, inDt, arr.shape[0], arr.shape[1], outPtr),
      );
      if (res !== null) return res;
    }
    try {
      return withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(mod, mod.color_rgb2gray(ptr, dt, sh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function gray2rgb(image: ArrayInput, options?: ChannelAxisOptions): NDArray {
    const arr = asNDArray(image);
    const axis = resolveChannelAxis(options, arr.ndim + 1);
    try {
      const out = withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(mod, mod.color_gray2rgb(ptr, dt, sh)),
      );
      return axis === out.ndim - 1 ? out : out.moveaxis(-1, axis);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function gray2rgba(
    image: ArrayInput,
    alphaOrOpts?: number | ArrayInput | (ChannelAxisOptions & { alpha?: number | ArrayInput | null }) | null,
    options?: ChannelAxisOptions,
  ): NDArray {
    const arr = asNDArray(image);
    let alphaVal: number | ArrayInput | null | undefined;
    let axisOpt: ChannelAxisOptions | undefined = options;
    if (
      alphaOrOpts !== null &&
      typeof alphaOrOpts === 'object' &&
      !(alphaOrOpts instanceof NDArray) &&
      !Array.isArray(alphaOrOpts) &&
      !ArrayBuffer.isView(alphaOrOpts)
    ) {
      alphaVal = alphaOrOpts.alpha;
      axisOpt = alphaOrOpts;
    } else {
      alphaVal = alphaOrOpts;
    }
    const axis = resolveChannelAxis(axisOpt, arr.ndim + 1);
    let alphaArr: NDArray;
    if (alphaVal === null || alphaVal === undefined) {
      const limit = dtypeUpperLimit(arr.dtype);
      const buf = allocTypedArray(arr.dtype, 1);
      (buf as any)[0] = limit;
      alphaArr = new NDArray(buf, [1], arr.dtype);
    } else if (typeof alphaVal === 'number') {
      const buf = allocTypedArray(arr.dtype, 1);
      if (arr.dtype === 'uint64' || arr.dtype === 'int64') {
        (buf as BigInt64Array | BigUint64Array)[0] = BigInt(Math.trunc(alphaVal));
      } else if (arr.dtype === 'bool') {
        (buf as Uint8Array)[0] = alphaVal ? 1 : 0;
      } else {
        (buf as any)[0] = alphaVal;
      }
      alphaArr = new NDArray(buf, [1], arr.dtype);
    } else {
      const rawAlpha = asNDArray(alphaVal);
      alphaArr = rawAlpha.dtype === arr.dtype ? rawAlpha : rawAlpha.astype(arr.dtype);
    }
    try {
      const out = withInputPair(arr, alphaArr, (ptr, dt, sh, aptr, adt, ash) =>
        readOutputArray(mod, mod.color_gray2rgba(ptr, dt, sh, aptr, adt, ash)),
      );
      return axis === out.ndim - 1 ? out : out.moveaxis(-1, axis);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function rgba2rgb(
    rgba: ArrayInput,
    bgOrOpts?: readonly number[] | (ChannelAxisOptions & { background?: readonly number[] }),
    options?: ChannelAxisOptions,
  ): NDArray {
    let background: readonly number[] = [1, 1, 1];
    let axisOpt: ChannelAxisOptions | undefined = options;
    if (bgOrOpts && !Array.isArray(bgOrOpts) && typeof bgOrOpts === 'object') {
      const o = bgOrOpts as ChannelAxisOptions & { background?: readonly number[] };
      background = o.background ?? [1, 1, 1];
      axisOpt = o;
    } else if (Array.isArray(bgOrOpts)) {
      background = bgOrOpts;
    }
    if (background.length !== 3) {
      throw new Error(`background must be an array-like containing 3 RGB values. Got ${background.length} items`);
    }
    const { arr, axis } = moveChannelLast(rgba, axisOpt);
    try {
      const out = withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(mod, mod.color_rgba2rgb(ptr, dt, sh, background[0], background[1], background[2])),
      );
      return axis === arr.ndim - 1 ? out : out.moveaxis(-1, axis);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  const rgb2yuv = (rgb: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(rgb, ColorTransformId.rgb2yuv, options);
  const yuv2rgb = (yuv: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(yuv, ColorTransformId.yuv2rgb, options);
  const rgb2yiq = (rgb: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(rgb, ColorTransformId.rgb2yiq, options);
  const yiq2rgb = (yiq: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(yiq, ColorTransformId.yiq2rgb, options);
  const rgb2ypbpr = (rgb: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(rgb, ColorTransformId.rgb2ypbpr, options);
  const ypbpr2rgb = (ypbpr: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(ypbpr, ColorTransformId.ypbpr2rgb, options);
  const rgb2ycbcr = (rgb: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(rgb, ColorTransformId.rgb2ycbcr, options);
  const ycbcr2rgb = (ycbcr: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(ycbcr, ColorTransformId.ycbcr2rgb, options);
  const rgb2ydbdr = (rgb: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(rgb, ColorTransformId.rgb2ydbdr, options);
  const ydbdr2rgb = (ydbdr: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(ydbdr, ColorTransformId.ydbdr2rgb, options);
  const rgb2rgbcie = (rgb: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(rgb, ColorTransformId.rgb2rgbcie, options);
  const rgbcie2rgb = (rgbcie: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(rgbcie, ColorTransformId.rgbcie2rgb, options);
  const rgb2xyz = (rgb: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(rgb, ColorTransformId.rgb2xyz, options);
  const xyz2rgb = (xyz: ArrayInput, options?: ChannelAxisOptions) => runColorTransform(xyz, ColorTransformId.xyz2rgb, options);

  const rgb2hsv = (rgb: ArrayInput, options?: ChannelAxisOptions) =>
    runPerceptual(rgb, PerceptualTransformId.rgb2hsv, 'D65', '2', options, false);
  const hsv2rgb = (hsv: ArrayInput, options?: ChannelAxisOptions) =>
    runPerceptual(hsv, PerceptualTransformId.hsv2rgb, 'D65', '2', options, false);
  const lab2lch = (lab: ArrayInput, options?: ChannelAxisOptions) =>
    runPerceptual(lab, PerceptualTransformId.lab2lch, 'D65', '2', options, false);
  const lch2lab = (lch: ArrayInput, options?: ChannelAxisOptions) =>
    runPerceptual(lch, PerceptualTransformId.lch2lab, 'D65', '2', options, false);
  const rgb2luv = (rgb: ArrayInput, options?: ChannelAxisOptions) =>
    runPerceptual(rgb, PerceptualTransformId.rgb2luv, 'D65', '2', options, true);
  const luv2rgb = (luv: ArrayInput, options?: ChannelAxisOptions) =>
    runPerceptual(luv, PerceptualTransformId.luv2rgb, 'D65', '2', options, true);

  const xyz2lab = (xyz: ArrayInput, optOrIll?: string | CieOptions, observer?: string, options?: ChannelAxisOptions) => {
    const args = resolveCieArgs(optOrIll, observer, options);
    return runPerceptual(xyz, PerceptualTransformId.xyz2lab, args.illuminant, args.observer, args.channelAxis, true);
  };
  const lab2xyz = (lab: ArrayInput, optOrIll?: string | CieOptions, observer?: string, options?: ChannelAxisOptions) => {
    const args = resolveCieArgs(optOrIll, observer, options);
    return runPerceptual(lab, PerceptualTransformId.lab2xyz, args.illuminant, args.observer, args.channelAxis, true);
  };
  const rgb2lab = (rgb: ArrayInput, optOrIll?: string | CieOptions, observer?: string, options?: ChannelAxisOptions) => {
    const args = resolveCieArgs(optOrIll, observer, options);
    return runPerceptual(rgb, PerceptualTransformId.rgb2lab, args.illuminant, args.observer, args.channelAxis, true);
  };
  const lab2rgb = (lab: ArrayInput, optOrIll?: string | CieOptions, observer?: string, options?: ChannelAxisOptions) => {
    const args = resolveCieArgs(optOrIll, observer, options);
    return runPerceptual(lab, PerceptualTransformId.lab2rgb, args.illuminant, args.observer, args.channelAxis, true);
  };
  const xyz2luv = (xyz: ArrayInput, optOrIll?: string | CieOptions, observer?: string, options?: ChannelAxisOptions) => {
    const args = resolveCieArgs(optOrIll, observer, options);
    return runPerceptual(xyz, PerceptualTransformId.xyz2luv, args.illuminant, args.observer, args.channelAxis, true);
  };
  const luv2xyz = (luv: ArrayInput, optOrIll?: string | CieOptions, observer?: string, options?: ChannelAxisOptions) => {
    const args = resolveCieArgs(optOrIll, observer, options);
    return runPerceptual(luv, PerceptualTransformId.luv2xyz, args.illuminant, args.observer, args.channelAxis, true);
  };

  const separate_stains = (rgb: ArrayInput, conv_matrix: ArrayInput, options?: ChannelAxisOptions) =>
    runStain(rgb, conv_matrix, false, options);
  const combine_stains = (stains: ArrayInput, conv_matrix: ArrayInput, options?: ChannelAxisOptions) =>
    runStain(stains, conv_matrix, true, options);
  const rgb2hed = (rgb: ArrayInput, options?: ChannelAxisOptions) =>
    runStain(rgb, HED_FROM_RGB, false, options);
  const hed2rgb = (hed: ArrayInput, options?: ChannelAxisOptions) =>
    runStain(hed, RGB_FROM_HED, true, options);

  function convert_colorspace(
    arr: ArrayInput,
    fromspace: string,
    tospace: string,
    options?: ChannelAxisOptions,
  ): NDArray {
    const fromKey = fromspace.toLowerCase();
    const toKey = tospace.toLowerCase();
    const fromMap: Record<string, (img: ArrayInput, opt?: ChannelAxisOptions) => NDArray> = {
      rgb: (img) => asNDArray(img),
      hsv: hsv2rgb,
      'rgb cie': rgbcie2rgb,
      xyz: xyz2rgb,
      yuv: yuv2rgb,
      yiq: yiq2rgb,
      ypbpr: ypbpr2rgb,
      ycbcr: ycbcr2rgb,
      ydbdr: ydbdr2rgb,
    };
    const toMap: Record<string, (img: ArrayInput, opt?: ChannelAxisOptions) => NDArray> = {
      rgb: (img) => asNDArray(img),
      hsv: rgb2hsv,
      'rgb cie': rgb2rgbcie,
      xyz: rgb2xyz,
      yuv: rgb2yuv,
      yiq: rgb2yiq,
      ypbpr: rgb2ypbpr,
      ycbcr: rgb2ycbcr,
      ydbdr: rgb2ydbdr,
    };
    if (!(fromKey in fromMap)) {
      throw new Error(`\`fromspace\` has to be one of ${Object.keys(fromMap).join(', ')}`);
    }
    if (!(toKey in toMap)) {
      throw new Error(`\`tospace\` has to be one of ${Object.keys(toMap).join(', ')}`);
    }
    const rgb = fromMap[fromKey](arr, options);
    return toMap[toKey](rgb, options);
  }

  function isSameArrayData(a: NDArray, b: NDArray): boolean {
    return a === b || (
      a.dtype === b.dtype &&
      a.shape.length === b.shape.length &&
      a.data.buffer === b.data.buffer &&
      a.data.byteOffset === b.data.byteOffset &&
      a.data.byteLength === b.data.byteLength &&
      a.shape.every((size, axis) => size === b.shape[axis])
    );
  }

  function withInputPair<T>(
    a: NDArray,
    b: NDArray,
    fn: (p1: number, dt1: number, sh1: any, p2: number, dt2: number, sh2: any) => T,
  ): T {
    if (isSameArrayData(a, b)) {
      return withInputBuffer(mod, a, (p1, dt1, sh1) =>
        fn(p1, dt1, sh1, p1, dt1, sh1),
      );
    }
    return withInputBuffer(mod, a, (p1, dt1, sh1) =>
      withInputBuffer(mod, b, (p2, dt2, sh2) =>
        fn(p1, dt1, sh1, p2, dt2, sh2),
      ),
    );
  }

  function prepareDeltaEPair(lab1: ArrayInput, lab2: ArrayInput, opt?: ChannelAxisOptions | number): [NDArray, NDArray] {
    const aMoved = sliceFirst3Channels(moveChannelLast(lab1, opt).arr);
    if (lab1 === lab2) {
      return [aMoved, aMoved];
    }
    const bMoved = sliceFirst3Channels(moveChannelLast(lab2, opt).arr);
    if (isSameArrayData(aMoved, bMoved)) {
      return [aMoved, aMoved];
    }
    return broadcastLastAxis3(aMoved, bMoved);
  }

  function deltaE_cie76(lab1: ArrayInput, lab2: ArrayInput, opt?: ChannelAxisOptions | number): NDArray {
    const [a, b] = prepareDeltaEPair(lab1, lab2, opt);
    try {
      return withInputPair(a, b, (p1, dt1, sh1, p2, dt2, sh2) =>
        readOutputArray(mod, mod.color_delta_e76(p1, dt1, sh1, p2, dt2, sh2)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function deltaE_ciede94(
    lab1: ArrayInput,
    lab2: ArrayInput,
    kHOrOpts: number | (ChannelAxisOptions & { kH?: number; kC?: number; kL?: number; k1?: number; k2?: number }) = 1,
    kC = 1,
    kL = 1,
    k1 = 0.045,
    k2 = 0.015,
    options?: ChannelAxisOptions,
  ): NDArray {
    let rKH = 1, rKC = 1, rKL = 1, rK1 = 0.045, rK2 = 0.015;
    let opt = options;
    if (typeof kHOrOpts === 'object' && kHOrOpts !== null) {
      rKH = kHOrOpts.kH ?? 1;
      rKC = kHOrOpts.kC ?? 1;
      rKL = kHOrOpts.kL ?? 1;
      rK1 = kHOrOpts.k1 ?? 0.045;
      rK2 = kHOrOpts.k2 ?? 0.015;
      opt = kHOrOpts;
    } else {
      rKH = kHOrOpts;
      rKC = kC;
      rKL = kL;
      rK1 = k1;
      rK2 = k2;
    }
    const [a, b] = prepareDeltaEPair(lab1, lab2, opt);
    try {
      return withInputPair(a, b, (p1, dt1, sh1, p2, dt2, sh2) =>
        readOutputArray(mod, mod.color_delta_e(p1, dt1, sh1, p2, dt2, sh2, 0, rKL, rKC, rKH, rK1, rK2)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function deltaE_ciede2000(
    lab1: ArrayInput,
    lab2: ArrayInput,
    kLOrOpts: number | (ChannelAxisOptions & { kL?: number; kC?: number; kH?: number }) = 1,
    kC = 1,
    kH = 1,
    options?: ChannelAxisOptions,
  ): NDArray {
    let rKL = 1, rKC = 1, rKH = 1;
    let opt = options;
    if (typeof kLOrOpts === 'object' && kLOrOpts !== null) {
      rKL = kLOrOpts.kL ?? 1;
      rKC = kLOrOpts.kC ?? 1;
      rKH = kLOrOpts.kH ?? 1;
      opt = kLOrOpts;
    } else {
      rKL = kLOrOpts;
      rKC = kC;
      rKH = kH;
    }
    const [a, b] = prepareDeltaEPair(lab1, lab2, opt);
    try {
      return withInputPair(a, b, (p1, dt1, sh1, p2, dt2, sh2) =>
        readOutputArray(mod, mod.color_delta_e(p1, dt1, sh1, p2, dt2, sh2, 1, rKL, rKC, rKH, 0.045, 0.015)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function deltaE_cmc(
    lab1: ArrayInput,
    lab2: ArrayInput,
    kLOrOpts: number | (ChannelAxisOptions & { kL?: number; kC?: number }) = 1,
    kC = 1,
    options?: ChannelAxisOptions,
  ): NDArray {
    let rKL = 1, rKC = 1;
    let opt = options;
    if (typeof kLOrOpts === 'object' && kLOrOpts !== null) {
      rKL = kLOrOpts.kL ?? 1;
      rKC = kLOrOpts.kC ?? 1;
      opt = kLOrOpts;
    } else {
      rKL = kLOrOpts;
      rKC = kC;
    }
    const [a, b] = prepareDeltaEPair(lab1, lab2, opt);
    try {
      return withInputPair(a, b, (p1, dt1, sh1, p2, dt2, sh2) =>
        readOutputArray(mod, mod.color_delta_e(p1, dt1, sh1, p2, dt2, sh2, 2, rKL, rKC, 1, 0.045, 0.015)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function label2rgb(
    label: ArrayInput,
    imageOrOpts?: ArrayInput | Label2RgbOptions | null,
    colors: Array<string | readonly number[]> | NDArray | null = null,
    alpha = 0.3,
    bg_label = 0,
    bg_color: string | readonly number[] | null = [0, 0, 0],
    image_alpha = 1,
    kind: 'overlay' | 'avg' = 'overlay',
    options?: { saturation?: number; channel_axis?: number; channelAxis?: number },
  ): NDArray {
    const labelArr = asNDArray(label);
    let image: ArrayInput | null | undefined;
    let optsColors = colors;
    let optsAlpha = alpha;
    let optsBgLabel = bg_label;
    let optsBgColor = bg_color;
    let optsImageAlpha = image_alpha;
    let optsKind = kind;
    let optsSat = options?.saturation ?? 0;
    let optsAxis = options?.channel_axis ?? options?.channelAxis ?? -1;

    if (
      imageOrOpts !== null &&
      imageOrOpts !== undefined &&
      typeof imageOrOpts === 'object' &&
      !(imageOrOpts instanceof NDArray) &&
      !Array.isArray(imageOrOpts) &&
      !ArrayBuffer.isView(imageOrOpts)
    ) {
      const o = imageOrOpts as Label2RgbOptions;
      image = o.image;
      optsColors = o.colors !== undefined ? o.colors : null;
      optsAlpha = o.alpha ?? 0.3;
      optsBgLabel = o.bg_label ?? 0;
      optsBgColor = o.bg_color !== undefined ? o.bg_color : [0, 0, 0];
      optsImageAlpha = o.image_alpha ?? 1;
      optsKind = o.kind ?? 'overlay';
      optsSat = o.saturation ?? 0;
      optsAxis = o.channel_axis ?? o.channelAxis ?? -1;
    } else {
      image = imageOrOpts;
    }

    if (optsKind !== 'overlay' && optsKind !== 'avg') {
      throw new Error("`kind` must be either 'overlay' or 'avg'.");
    }

    let movedImg: NDArray | null = null;
    if (image !== null && image !== undefined) {
      const rawImg = asNDArray(image);
      const ax = resolveChannelAxis(optsAxis, rawImg.ndim);
      movedImg = ax === rawImg.ndim - 1 ? rawImg : rawImg.moveaxis(ax, -1);
    }

    const hasBgColor = optsBgColor !== null && optsBgColor !== undefined;
    const bgVec = resolveColorVector(hasBgColor ? optsBgColor! : [0, 0, 0]);
    const paletteFlat: number[] = [bgVec[0], bgVec[1], bgVec[2]];

    if (optsKind === 'overlay') {
      if (optsColors === null || optsColors === undefined) {
        for (const name of LABEL_DEFAULT_COLORS) {
          const rgb = RGB_COLORS[name];
          paletteFlat.push(rgb[0], rgb[1], rgb[2]);
        }
      } else if (optsColors instanceof NDArray) {
        if (optsColors.ndim !== 2 || optsColors.shape[1] < 3) {
          throw new Error('colors NDArray must have shape (N, 3)');
        }
        const ch = optsColors.shape[1];
        for (let i = 0; i < optsColors.shape[0]; ++i) {
          paletteFlat.push(
            Number((optsColors.data as any)[i * ch]),
            Number((optsColors.data as any)[i * ch + 1]),
            Number((optsColors.data as any)[i * ch + 2]),
          );
        }
      } else {
        for (const c of optsColors) {
          const rgb = resolveColorVector(c);
          paletteFlat.push(rgb[0], rgb[1], rgb[2]);
        }
      }
      if (paletteFlat.length < 6) {
        throw new Error('colors must contain at least one color');
      }
    } else {
      paletteFlat.push(0, 0, 0);
    }

    try {
      const palVec = toVecDouble(mod, paletteFlat);
      try {
        const out = withInputBuffer(mod, labelArr, (lptr, ldt, lsh) =>
          withOptionalInputBuffer(mod, movedImg, (iptr, idt, ish) =>
            readOutputArray(
              mod,
              mod.color_label2rgb(
                lptr, ldt, lsh,
                iptr, idt, ish,
                palVec, optsAlpha, optsBgLabel,
                bgVec[0], bgVec[1], bgVec[2], hasBgColor,
                optsImageAlpha, optsKind === 'overlay', optsSat,
              ),
            ),
          ),
        );
        const outAxis = resolveChannelAxis(optsAxis, out.ndim);
        return outAxis === out.ndim - 1 ? out : out.moveaxis(-1, outAxis);
      } finally {
        palVec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function apply_lut_3d(image: ArrayInput, lut: ArrayInput): NDArray {
    const img = asNDArray(image);
    const lutArr = asNDArray(lut);
    try {
      return withInputBuffer(mod, img, (ip, idt, ish) =>
        withInputBuffer(mod, lutArr, (lp, ldt, lsh) => {
          const out = mod.exposed_apply_lut_3d(ip, idt, ish, lp, ldt, lsh);
          try {
            return readOutputArray(mod, out);
          } finally {
            out.delete?.();
          }
        }),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function runSimpleColorOp(
    input: ArrayInput,
    fn: (ptr: number, dt: number, sh: any) => any,
    options?: ChannelAxisOptions,
  ): NDArray {
    const { arr, axis } = moveChannelLast(input, options);
    try {
      const out = withInputBuffer(mod, arr, (ptr, dt, sh) =>
        readOutputArray(mod, fn(ptr, dt, sh)),
      );
      return axis === arr.ndim - 1 ? out : out.moveaxis(-1, axis);
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function demosaic_bayer(
    bayer: NDArrayInput,
    patternOrOpts: string | DemosaicBayerOptions = 'RGGB',
    method: DemosaicMethod | string = 'malvar',
  ): NDArray {
    let patternStr = 'RGGB';
    let methodStr: string = 'malvar';
    if (isOptionsObject(patternOrOpts)) {
      patternStr = patternOrOpts.pattern ?? 'RGGB';
      methodStr = patternOrOpts.method ?? 'malvar';
    } else {
      patternStr = patternOrOpts;
      methodStr = method;
    }
    const normalizedMethod = String(methodStr).toLowerCase();
    if (normalizedMethod !== 'malvar' && normalizedMethod !== 'ahd' && normalizedMethod !== 'rcd') {
      throw new Error(`Unsupported demosaic method: ${methodStr}`);
    }
    try {
      return withInputBuffer(mod, bayer, (ptr, dt, sh) =>
        readOutputArray(mod, ext.color_demosaic_bayer(ptr, dt, sh, patternStr, normalizedMethod)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  const rgb2oklab = (rgb: ArrayInput, options?: ChannelAxisOptions): NDArray =>
    runSimpleColorOp(rgb, (p, dt, sh) => mod.color_rgb2oklab(p, dt, sh), options);

  const oklab2rgb = (oklab: ArrayInput, options?: ChannelAxisOptions): NDArray =>
    runSimpleColorOp(oklab, (p, dt, sh) => mod.color_oklab2rgb(p, dt, sh), options);

  const rgb2oklch = (rgb: ArrayInput, options?: ChannelAxisOptions): NDArray =>
    runSimpleColorOp(rgb, (p, dt, sh) => mod.color_rgb2oklch(p, dt, sh), options);

  const oklch2rgb = (oklch: ArrayInput, options?: ChannelAxisOptions): NDArray =>
    runSimpleColorOp(oklch, (p, dt, sh) => mod.color_oklch2rgb(p, dt, sh), options);

  function rgb2ictcp(
    rgb: ArrayInput,
    peakOrOpts: number | (ChannelAxisOptions & { peak_nits?: number }) = 10000.0,
    options?: ChannelAxisOptions,
  ): NDArray {
    let peakNits = 10000.0;
    let axisOpt = options;
    if (typeof peakOrOpts === 'object' && peakOrOpts !== null) {
      peakNits = peakOrOpts.peak_nits ?? 10000.0;
      axisOpt = peakOrOpts;
    } else {
      peakNits = peakOrOpts;
    }
    return runSimpleColorOp(rgb, (p, dt, sh) => mod.color_rgb2ictcp(p, dt, sh, peakNits), axisOpt);
  }

  function ictcp2rgb(
    ictcp: ArrayInput,
    peakOrOpts: number | (ChannelAxisOptions & { peak_nits?: number }) = 10000.0,
    options?: ChannelAxisOptions,
  ): NDArray {
    let peakNits = 10000.0;
    let axisOpt = options;
    if (typeof peakOrOpts === 'object' && peakOrOpts !== null) {
      peakNits = peakOrOpts.peak_nits ?? 10000.0;
      axisOpt = peakOrOpts;
    } else {
      peakNits = peakOrOpts;
    }
    return runSimpleColorOp(ictcp, (p, dt, sh) => mod.color_ictcp2rgb(p, dt, sh, peakNits), axisOpt);
  }

  function white_balance(
    rgb: ArrayInput,
    methodOrOpts: string | (ChannelAxisOptions & { method?: string; p?: number }) = 'gray_world',
    p = 6.0,
    options?: ChannelAxisOptions,
  ): NDArray {
    let methodStr = 'gray_world';
    let pVal = 6.0;
    let axisOpt = options;
    if (typeof methodOrOpts === 'object' && methodOrOpts !== null) {
      methodStr = methodOrOpts.method ?? 'gray_world';
      pVal = methodOrOpts.p ?? 6.0;
      axisOpt = methodOrOpts;
    } else {
      methodStr = methodOrOpts;
      pVal = p;
    }
    return runSimpleColorOp(rgb, (ptr, dt, sh) => mod.color_white_balance(ptr, dt, sh, methodStr, pVal), axisOpt);
  }

  function retinex_msrcr(
    rgb: ArrayInput,
    sigmasOrOpts:
      | readonly number[]
      | (ChannelAxisOptions & {
          sigmas?: readonly number[];
          alpha?: number;
          beta?: number;
          gain?: number;
          offset?: number;
        }) = [15.0, 80.0, 250.0],
    alpha = 125.0,
    beta = 46.0,
    gain = 1.0,
    offset = 0.0,
    options?: ChannelAxisOptions,
  ): NDArray {
    let sigmas: readonly number[] = [15.0, 80.0, 250.0];
    let rAlpha = alpha;
    let rBeta = beta;
    let rGain = gain;
    let rOffset = offset;
    let axisOpt = options;
    if (!Array.isArray(sigmasOrOpts) && typeof sigmasOrOpts === 'object' && sigmasOrOpts !== null) {
      const o = sigmasOrOpts as ChannelAxisOptions & {
        sigmas?: readonly number[];
        alpha?: number;
        beta?: number;
        gain?: number;
        offset?: number;
      };
      sigmas = o.sigmas ?? [15.0, 80.0, 250.0];
      rAlpha = o.alpha ?? 125.0;
      rBeta = o.beta ?? 46.0;
      rGain = o.gain ?? 1.0;
      rOffset = o.offset ?? 0.0;
      axisOpt = o;
    } else {
      sigmas = sigmasOrOpts as readonly number[];
    }
    const { arr, axis } = moveChannelLast(rgb, axisOpt);
    try {
      const sigmasVec = toVecDouble(mod, sigmas);
      try {
        const out = withInputBuffer(mod, arr, (ptr, dt, sh) =>
          readOutputArray(mod, mod.color_retinex_msrcr(ptr, dt, sh, sigmasVec, rAlpha, rBeta, rGain, rOffset)),
        );
        return axis === arr.ndim - 1 ? out : out.moveaxis(-1, axis);
      } finally {
        sigmasVec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function transfer_color_ot(
    source: NDArrayInput,
    target: NDArrayInput,
    nProjectionsOrOpts: number | TransferColorOtOptions = 32,
    iterations = 10,
    seed = 0,
  ): NDArray {
    let nProjectionsVal = 32;
    let iterationsVal = iterations;
    let seedVal = seed;
    if (isOptionsObject(nProjectionsOrOpts)) {
      nProjectionsVal = nProjectionsOrOpts.n_projections ?? 32;
      iterationsVal = nProjectionsOrOpts.iterations ?? iterations;
      seedVal = nProjectionsOrOpts.seed ?? seed;
    } else {
      nProjectionsVal = nProjectionsOrOpts;
    }
    try {
      return withInputBuffer(mod, source, (sPtr, sDt, sSh) =>
        withInputBuffer(mod, target, (tPtr, tDt, tSh) =>
          readOutputArray(
            mod,
            ext.color_transfer_color_ot(
              sPtr,
              sDt,
              sSh,
              tPtr,
              tDt,
              tSh,
              Math.trunc(nProjectionsVal),
              Math.trunc(iterationsVal),
              Number(seedVal),
            ),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function correct_vignetting(
    image: NDArrayInput,
    k1OrOpts: number | CorrectVignettingOptions = -0.2,
    k2 = 0.0,
    k3 = 0.0,
    center: readonly [number, number] | readonly number[] | NDArrayInput | null = null,
    inv = false,
  ): NDArray {
    let k1Val = -0.2;
    let k2Val = k2;
    let k3Val = k3;
    let centerVal: readonly [number, number] | readonly number[] | NDArrayInput | null | undefined = center;
    let invVal = inv;
    if (isOptionsObject(k1OrOpts)) {
      k1Val = k1OrOpts.k1 ?? -0.2;
      k2Val = k1OrOpts.k2 ?? k2;
      k3Val = k1OrOpts.k3 ?? k3;
      centerVal = k1OrOpts.center ?? null;
      invVal = k1OrOpts.inv ?? inv;
    } else {
      k1Val = k1OrOpts;
    }
    const { hasCenter, cx, cy } = parseOptionalCenter(centerVal);
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          ext.color_correct_vignetting(
            ptr,
            dt,
            sh,
            Number(k1Val),
            Number(k2Val),
            Number(k3Val),
            hasCenter,
            cx,
            cy,
            Boolean(invVal),
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function correct_chromatic_aberration(
    image: NDArrayInput,
    redScaleOrOpts: number | CorrectChromaticAberrationOptions = 1.005,
    blue_scale = 0.995,
    center: readonly [number, number] | readonly number[] | NDArrayInput | null = null,
  ): NDArray {
    let redScaleVal = 1.005;
    let blueScaleVal = blue_scale;
    let centerVal: readonly [number, number] | readonly number[] | NDArrayInput | null | undefined = center;
    if (isOptionsObject(redScaleOrOpts)) {
      redScaleVal = redScaleOrOpts.red_scale ?? 1.005;
      blueScaleVal = redScaleOrOpts.blue_scale ?? blue_scale;
      centerVal = redScaleOrOpts.center ?? null;
    } else {
      redScaleVal = redScaleOrOpts;
    }
    const { hasCenter, cx, cy } = parseOptionalCenter(centerVal);
    try {
      return withInputBuffer(mod, image, (ptr, dt, sh) =>
        readOutputArray(
          mod,
          ext.color_correct_chromatic_aberration(
            ptr,
            dt,
            sh,
            Number(redScaleVal),
            Number(blueScaleVal),
            hasCenter,
            cx,
            cy,
          ),
        ),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  return {
    apply_lut_3d,
    combine_stains,
    convert_colorspace,
    correct_chromatic_aberration,
    correct_vignetting,
    deltaE_cie76,
    deltaE_ciede2000,
    deltaE_ciede94,
    deltaE_cmc,
    demosaic_bayer,
    gray2rgb,
    gray2rgba,
    hed2rgb,
    hsv2rgb,
    ictcp2rgb,
    lab2lch,
    lab2rgb,
    lab2xyz,
    label2rgb,
    lch2lab,
    luv2rgb,
    luv2xyz,
    oklab2rgb,
    oklch2rgb,
    retinex_msrcr,
    rgb2gray,
    rgb2hed,
    rgb2hsv,
    rgb2ictcp,
    rgb2lab,
    rgb2luv,
    rgb2oklab,
    rgb2oklch,
    rgb2rgbcie,
    rgb2xyz,
    rgb2ycbcr,
    rgb2ydbdr,
    rgb2yiq,
    rgb2ypbpr,
    rgb2yuv,
    rgba2rgb,
    rgbcie2rgb,
    separate_stains,
    transfer_color_ot,
    white_balance,
    xyz2lab,
    xyz2luv,
    xyz2rgb,
    xyz_tristimulus_values,
    ycbcr2rgb,
    ydbdr2rgb,
    yiq2rgb,
    ypbpr2rgb,
    yuv2rgb,
  };
}
