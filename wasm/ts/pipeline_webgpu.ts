import { NDArray } from './ndarray.js';
import type { DTypeName } from './types.js';

export type WebGpuBorderMode = 'nearest' | 'reflect';
export type WebGpuGaussianPrecision = 'precise' | 'fast';
export type WebGpuBinaryOp = 'sub' | 'mul' | 'div' | 'min' | 'max';

export type WebGpuOpDesc =
  | { op: 'rgb2gray' }
  | { op: 'gaussian'; sigma?: number; mode?: WebGpuBorderMode; truncate?: number; precision?: WebGpuGaussianPrecision }
  | { op: 'sobel' }
  | { op: 'prewitt' }
  | { op: 'scharr' }
  | { op: 'float32' }
  | { op: 'float64' }
  | { op: 'scale'; value: number }
  | { op: 'add'; value: number }
  | { op: 'clamp' }
  | { op: 'greater'; threshold: number }
  | { op: 'invert' }
  | { op: 'boxFilter'; radius?: number; mode?: WebGpuBorderMode }
  | { op: 'iirGaussian'; sigma?: number; mode?: WebGpuBorderMode }
  | { op: 'remap'; mapY: NDArray; mapX: NDArray; order?: number; mode?: WebGpuBorderMode; cval?: number }
  | { op: 'parabolicEnvelope'; scale?: number; lower?: boolean }
  | { op: 'integral' }
  | { op: 'binaryPointwise'; other: NDArray; binaryOp?: WebGpuBinaryOp };

export interface WgslShaderSpec {
  wgsl: string;
  bindings: number;
  uniformBytes: number;
  workgroups: (h: number, w: number, maxPerDimension?: number) => [number, number, number];
}

export interface WebGpuBufferLike {
  readonly size: number;
  mapAsync?(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange?(offset?: number, size?: number): ArrayBuffer;
  unmap?(): void;
  destroy?(): void;
}

export interface WebGpuBindGroupLayoutLike {}
export interface WebGpuBindGroupLike {}

export interface WebGpuComputePipelineLike {
  getBindGroupLayout(index: number): WebGpuBindGroupLayoutLike;
}

export interface WebGpuComputePassEncoderLike {
  setPipeline(pipeline: WebGpuComputePipelineLike): void;
  setBindGroup(index: number, bindGroup: WebGpuBindGroupLike): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface WebGpuCommandEncoderLike {
  beginComputePass(): WebGpuComputePassEncoderLike;
  copyBufferToBuffer(
    source: WebGpuBufferLike,
    sourceOffset: number,
    destination: WebGpuBufferLike,
    destinationOffset: number,
    size: number,
  ): void;
  finish(): unknown;
}

export interface WebGpuQueueLike {
  writeBuffer(
    buffer: WebGpuBufferLike,
    bufferOffset: number,
    data: ArrayBufferView | ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void;
  submit(commandBuffers: unknown[]): void;
}

export interface WebGpuDeviceLike {
  readonly queue: WebGpuQueueLike;
  readonly limits?: {
    readonly maxComputeWorkgroupsPerDimension: number;
    readonly maxStorageBufferBindingSize?: number;
  };
  createShaderModule(descriptor: { code: string }): unknown;
  createComputePipeline(descriptor: {
    layout: 'auto';
    compute: { module: unknown; entryPoint: string };
  }): WebGpuComputePipelineLike;
  createBindGroup(descriptor: {
    layout: WebGpuBindGroupLayoutLike;
    entries: Array<{ binding: number; resource: { buffer: WebGpuBufferLike } }>;
  }): WebGpuBindGroupLike;
  createBuffer(descriptor: {
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
  }): WebGpuBufferLike;
  createCommandEncoder(): WebGpuCommandEncoderLike;
  destroy?(): void;
}

export interface WebGpuExecutorOptions {
  /** Allow downcasting float64 inputs/stages to float32 on WebGPU (default: false). */
  allowFloat64Downcast?: boolean;
}

export class WebGpuUnsupportedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WebGpuUnsupportedError';
  }
}

const GPU_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

const GPU_MAP_MODE_READ = 0x0001;
const DEFAULT_MAX_WORKGROUPS = 65535;

const WGSL_POINTWISE_ENTRY = `
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let i: u32 = gid.x + gid.y * groups.x * 256u;
  if (i >= params.pixels) { return; }`;

const WGSL_MAP_BOUND = `
fn map_bound(coord: i32, n: i32, reflect_mode: u32) -> i32 {
  if (n <= 1) { return 0; }
  if (reflect_mode == 0u) {
    return clamp(coord, 0, n - 1);
  }
  let period: i32 = 2 * n;
  var rem: i32 = coord % period;
  if (rem < 0) { rem = rem + period; }
  if (rem < n) { return rem; }
  return period - 1 - rem;
}
`;

const WGSL_IS_NAN = `
// WGSL rejects non-finite f32 constant expressions. Convert the bits at runtime.
fn special_f32(bits: u32) -> f32 {
  return bitcast<f32>(bits);
}
fn is_nan_f32(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}
fn is_finite_f32(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7F800000u) < 0x7F800000u;
}
`;

export async function webgpuAvailable(): Promise<boolean> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
    return false;
  }
  const gpu = (navigator as unknown as { gpu?: { requestAdapter?: () => Promise<unknown> } }).gpu;
  if (!gpu) {
    return false;
  }
  if (typeof gpu.requestAdapter === 'function') {
    try {
      const adapter = await gpu.requestAdapter();
      return Boolean(adapter);
    } catch {
      return false;
    }
  }
  return true;
}

export function generatePipelineOpWgsl(op: WebGpuOpDesc): WgslShaderSpec {
  const wg1d = (h: number, w: number, limit = DEFAULT_MAX_WORKGROUPS): [number, number, number] => {
    const count = Math.max(1, Math.ceil((h * w) / 256));
    const rows = Math.ceil(count / limit);
    return [Math.ceil(count / rows), rows, 1];
  };
  const wg2d = (h: number, w: number): [number, number, number] => [
    Math.max(1, Math.ceil(w / 16)),
    Math.max(1, Math.ceil(h / 16)),
    1,
  ];
  const wgLines = (h: number, w: number): [number, number, number] => [
    Math.max(1, Math.ceil(Math.max(h, w) / 256)),
    1,
    1,
  ];

  switch (op.op) {
    case 'rgb2gray':
      return {
        bindings: 3,
        uniformBytes: 16,
        workgroups: wg1d,
        wgsl: `
struct Params {
  pixels: u32,
  scale: f32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

${WGSL_POINTWISE_ENTRY}
  let base: u32 = i * 3u;
  let r: f32 = src[base];
  let g: f32 = src[base + 1u];
  let b: f32 = src[base + 2u];
  dst[i] = (r * 0.2125 + g * 0.7154 + b * 0.0721) * params.scale;
}
`,
      };

    case 'gaussian':
      return {
        bindings: 4,
        uniformBytes: 32,
        workgroups: wg2d,
        wgsl: `
struct Params {
  h: i32,
  w: i32,
  axis: i32,
  radius: i32,
  reflect_mode: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
${WGSL_MAP_BOUND}
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x: i32 = i32(gid.x);
  let y: i32 = i32(gid.y);
  if (x >= params.w || y >= params.h) { return; }
  let is_ax0: bool = (params.axis == 0);
  let n: i32 = select(params.w, params.h, is_ax0);
  let pos: i32 = select(x, y, is_ax0);
  let stride: i32 = select(1, params.w, is_ax0);
  let base: i32 = select(y * params.w, x, is_ax0);

  var sum: f32 = src[base + pos * stride] * weights[0];
  for (var k: i32 = 1; k <= params.radius; k = k + 1) {
    let i0: i32 = map_bound(pos - k, n, params.reflect_mode);
    let i1: i32 = map_bound(pos + k, n, params.reflect_mode);
    let v0: f32 = src[base + i0 * stride];
    let v1: f32 = src[base + i1 * stride];
    let wk: f32 = weights[k];
    sum = sum + (v0 * wk + v1 * wk);
  }
  dst[y * params.w + x] = sum;
}
`,
      };

    case 'sobel':
    case 'prewitt':
    case 'scharr':
      return {
        bindings: 3,
        uniformBytes: 16,
        workgroups: wg2d,
        wgsl: `
struct Params {
  h: i32,
  w: i32,
  smooth_a: f32,
  smooth_b: f32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x: i32 = i32(gid.x);
  let y: i32 = i32(gid.y);
  if (x >= params.w || y >= params.h) { return; }
  let xm: i32 = clamp(x - 1, 0, params.w - 1);
  let xp: i32 = clamp(x + 1, 0, params.w - 1);
  let ym: i32 = clamp(y - 1, 0, params.h - 1);
  let yp: i32 = clamp(y + 1, 0, params.h - 1);

  let tl: f32 = src[ym * params.w + xm];
  let tc: f32 = src[ym * params.w + x];
  let tr: f32 = src[ym * params.w + xp];
  let ml: f32 = src[y * params.w + xm];
  let mr: f32 = src[y * params.w + xp];
  let bl: f32 = src[yp * params.w + xm];
  let bc: f32 = src[yp * params.w + x];
  let br: f32 = src[yp * params.w + xp];

  let sa: f32 = params.smooth_a;
  let sb: f32 = params.smooth_b;
  let dx: f32 = (tr - tl) * sa + (mr - ml) * sb + (br - bl) * sa;
  let dy: f32 = (bl - tl) * sa + (bc - tc) * sb + (br - tr) * sa;
  dst[y * params.w + x] = sqrt(dx * dx + dy * dy) / 1.4142135623730951;
}
`,
      };

    case 'float32':
    case 'float64':
      return {
        bindings: 3,
        uniformBytes: 16,
        workgroups: wg1d,
        wgsl: `
// ${op.op === 'float64' ? 'float64 downcast to f32 when WebGPU f64 is unavailable' : 'float32 identity/cast'}
struct Params {
  pixels: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

${WGSL_POINTWISE_ENTRY}
  dst[i] = src[i];
}
`,
      };

    case 'scale':
      return {
        bindings: 3,
        uniformBytes: 16,
        workgroups: wg1d,
        wgsl: `
struct Params {
  pixels: u32,
  value: f32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

${WGSL_POINTWISE_ENTRY}
  dst[i] = src[i] * params.value;
}
`,
      };

    case 'add':
      return {
        bindings: 3,
        uniformBytes: 16,
        workgroups: wg1d,
        wgsl: `
struct Params {
  pixels: u32,
  value: f32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

${WGSL_POINTWISE_ENTRY}
  dst[i] = src[i] + params.value;
}
`,
      };

    case 'clamp':
      return {
        bindings: 3,
        uniformBytes: 16,
        workgroups: wg1d,
        wgsl: `
struct Params {
  pixels: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

${WGSL_POINTWISE_ENTRY}
  dst[i] = clamp(src[i], 0.0, 1.0);
}
`,
      };

    case 'greater':
      return {
        bindings: 3,
        uniformBytes: 16,
        workgroups: wg1d,
        wgsl: `
struct Params {
  pixels: u32,
  threshold: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

// Compare f32 bit patterns to preserve subnormals on flush-to-zero devices.
// Both signed zeros have the same key, with negative values in reverse order.
fn ordered_f32(bits: u32) -> u32 {
  let magnitude = bits & 0x7FFFFFFFu;
  return select(0x80000000u + magnitude, 0x80000000u - magnitude, bits >= 0x80000000u);
}

${WGSL_POINTWISE_ENTRY}
  let x = src[i];
  let t = params.threshold;
  let valid = max(x & 0x7FFFFFFFu, t & 0x7FFFFFFFu) <= 0x7F800000u;
  dst[i] = select(0.0, 1.0, valid && ordered_f32(x) > ordered_f32(t));
}
`,
      };

    case 'invert':
      return {
        bindings: 3,
        uniformBytes: 16,
        workgroups: wg1d,
        wgsl: `
struct Params {
  pixels: u32,
  mode: u32, // 0=f32 (1-x), 1=u8 (255-x), 2=bool (x==0 ? 1 : 0)
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

${WGSL_POINTWISE_ENTRY}
  let x: f32 = src[i];
  if (params.mode == 1u) {
    dst[i] = 255.0 - x;
  } else if (params.mode == 2u) {
    let bits: u32 = bitcast<u32>(x);
    dst[i] = select(0.0, 1.0, (bits & 0x7FFFFFFFu) == 0u);
  } else {
    dst[i] = 1.0 - x;
  }
}
`,
      };

    case 'boxFilter':
      return {
        bindings: 3,
        uniformBytes: 32,
        workgroups: wg2d,
        wgsl: `
struct Params {
  h: i32,
  w: i32,
  axis: i32,
  radius: i32,
  reflect_mode: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
${WGSL_MAP_BOUND}
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x: i32 = i32(gid.x);
  let y: i32 = i32(gid.y);
  if (x >= params.w || y >= params.h) { return; }
  let is_ax0: bool = (params.axis == 0);
  let n: i32 = select(params.w, params.h, is_ax0);
  let pos: i32 = select(x, y, is_ax0);
  let stride: i32 = select(1, params.w, is_ax0);
  let base: i32 = select(y * params.w, x, is_ax0);

  var sum: f32 = 0.0;
  for (var k: i32 = -params.radius; k <= params.radius; k = k + 1) {
    let idx: i32 = map_bound(pos + k, n, params.reflect_mode);
    sum = sum + src[base + idx * stride];
  }
  let win: f32 = f32(2 * params.radius + 1);
  dst[y * params.w + x] = sum / win;
}
`,
      };

    case 'iirGaussian':
      return {
        bindings: 5,
        uniformBytes: 16,
        workgroups: wgLines,
        wgsl: `
struct Params {
  h: i32,
  w: i32,
  axis: i32,
  pad0: i32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(3) var<storage, read> yvv: array<f32>; // [a1, a2, a3, B, M0..M8, sigma]
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx: i32 = i32(gid.x);
  let is_ax0: bool = (params.axis == 0);
  let n_lines: i32 = select(params.h, params.w, is_ax0);
  let n: i32 = select(params.w, params.h, is_ax0);
  if (idx >= n_lines || n <= 0) { return; }

  let stride: i32 = select(1, params.w, is_ax0);
  let line_stride: i32 = select(params.w, 1, is_ax0);
  let base: i32 = idx * line_stride;

  if (n == 1) {
    dst[base] = src[base];
    return;
  }

  let w_off: i32 = idx * (2 * n);
  let wr_off: i32 = w_off + n;
  let a1: f32 = yvv[0];
  let a2: f32 = yvv[1];
  let a3: f32 = yvv[2];
  let B: f32 = yvv[3];
  let sigma: f32 = yvv[13];
  let nf: f32 = f32(n);
  let large_sigma: bool = (3.0 * sigma > nf);

  var mean_v: f32 = 0.0;
  if (large_sigma) {
    for (var i: i32 = 0; i < n; i = i + 1) {
      mean_v = mean_v + src[base + i * stride];
    }
    mean_v = mean_v / nf;
  }

  let init_v: f32 = select(src[base + (n - 1) * stride], mean_v, large_sigma);
  var p1: f32 = init_v;
  var p2: f32 = init_v;
  var p3: f32 = init_v;
  var a0: f32 = 0.0;
  var a1_s: f32 = 0.0;
  var a2_s: f32 = 0.0;

  for (var i: i32 = n - 1; i >= 0; i = i - 1) {
    let x_v: f32 = src[base + i * stride];
    let val: f32 = B * x_v + a1 * p1 + a2 * p2 + a3 * p3;
    p3 = p2; p2 = p1; p1 = val;
    if (i == 0) { a0 = val; }
    if (i == 1) { a1_s = val; }
    if (i == 2) { a2_s = val; }
  }

  p1 = a0;
  p2 = a1_s;
  p3 = select(a1_s, a2_s, n > 2);

  for (var i: i32 = 0; i < n; i = i + 1) {
    let x_v: f32 = src[base + i * stride];
    let val: f32 = B * x_v + a1 * p1 + a2 * p2 + a3 * p3;
    p3 = p2; p2 = p1; p1 = val;
    scratch[w_off + i] = val;
  }

  for (var i: i32 = 0; i < n; i = i + 1) {
    let x_v: f32 = src[base + (n - 1 - i) * stride];
    let val: f32 = B * x_v + a1 * p1 + a2 * p2 + a3 * p3;
    p3 = p2; p2 = p1; p1 = val;
    scratch[wr_off + i] = val;
  }

  let u_plus: f32 = select(src[base], mean_v, large_sigma);
  let s0: f32 = scratch[wr_off + n - 1] - u_plus;
  let s1: f32 = scratch[wr_off + n - 2] - u_plus;
  let s2_src: f32 = select(scratch[w_off + n - 1], scratch[wr_off + max(0, n - 3)], n >= 3);
  let s2: f32 = s2_src - u_plus;

  p1 = yvv[4] * s0 + yvv[5] * s1 + yvv[6] * s2 + u_plus;
  p2 = yvv[7] * s0 + yvv[8] * s1 + yvv[9] * s2 + u_plus;
  p3 = yvv[10] * s0 + yvv[11] * s1 + yvv[12] * s2 + u_plus;

  for (var i: i32 = n - 2; i >= 0; i = i - 1) {
    let x_v: f32 = scratch[wr_off + i];
    let val: f32 = B * x_v + a1 * p1 + a2 * p2 + a3 * p3;
    p3 = p2; p2 = p1; p1 = val;
  }
  for (var i: i32 = n - 1; i >= 0; i = i - 1) {
    let x_v: f32 = scratch[w_off + i];
    let val: f32 = B * x_v + a1 * p1 + a2 * p2 + a3 * p3;
    p3 = p2; p2 = p1; p1 = val;
    dst[base + i * stride] = val;
  }
}
`,
      };

    case 'remap':
      return {
        bindings: 5,
        uniformBytes: 32,
        workgroups: wg2d,
        wgsl: `
struct Params {
  h: i32,
  w: i32,
  order: i32,
  reflect_mode: u32,
  cval: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> map_y: array<f32>;
@group(0) @binding(2) var<storage, read> map_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
${WGSL_MAP_BOUND}
${WGSL_IS_NAN}
fn extend_coord(c_in: f32, len_i: i32, reflect_mode: u32) -> f32 {
  if (len_i <= 1) { return 0.0; }
  let len_f: f32 = f32(len_i);
  if (reflect_mode == 0u) {
    return clamp(c_in, 0.0, len_f - 1.0);
  }
  if (c_in >= 0.0 && c_in <= len_f - 1.0) { return c_in; }
  let period: f32 = 2.0 * len_f;
  var c: f32 = c_in;
  if (c < 0.0) {
    if (c < -period) {
      c = c - trunc(c / period) * period;
      if (c == 0.0) { return 0.0; }
    }
    if (c < -len_f) { return c + period; }
    let mag: f32 = select(-c, 1e-6, c > -1e-6);
    return mag - 1.0;
  }
  c = c - trunc(c / period) * period;
  if (c >= len_f) { return period - c - 1.0; }
  return c;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x: i32 = i32(gid.x);
  let y: i32 = i32(gid.y);
  if (x >= params.w || y >= params.h) { return; }
  let idx: i32 = y * params.w + x;
  let ry: f32 = map_y[idx];
  let rx: f32 = map_x[idx];
  if (!is_finite_f32(ry) || !is_finite_f32(rx)) {
    dst[idx] = params.cval;
    return;
  }
  let cy: f32 = extend_coord(ry, params.h, params.reflect_mode);
  let cx: f32 = extend_coord(rx, params.w, params.reflect_mode);
  if (params.order == 0) {
    let iy: i32 = map_bound(i32(floor(cy + 0.5)), params.h, params.reflect_mode);
    let ix: i32 = map_bound(i32(floor(cx + 0.5)), params.w, params.reflect_mode);
    dst[idx] = src[iy * params.w + ix];
    return;
  }
  let fy: f32 = floor(cy);
  let fx: f32 = floor(cx);
  let dy: f32 = cy - fy;
  let dx: f32 = cx - fx;
  let iy: i32 = i32(fy);
  let ix: i32 = i32(fx);
  let my0: i32 = map_bound(iy, params.h, params.reflect_mode);
  let my1: i32 = map_bound(iy + 1, params.h, params.reflect_mode);
  let mx0: i32 = map_bound(ix, params.w, params.reflect_mode);
  let mx1: i32 = map_bound(ix + 1, params.w, params.reflect_mode);
  let v00: f32 = src[my0 * params.w + mx0];
  let v01: f32 = src[my0 * params.w + mx1];
  let v10: f32 = src[my1 * params.w + mx0];
  let v11: f32 = src[my1 * params.w + mx1];
  let top: f32 = (1.0 - dx) * v00 + dx * v01;
  let bot: f32 = (1.0 - dx) * v10 + dx * v11;
  dst[idx] = (1.0 - dy) * top + dy * bot;
}
`,
      };

    case 'parabolicEnvelope':
      return {
        bindings: 5,
        uniformBytes: 32,
        workgroups: wgLines,
        wgsl: `
struct Params {
  outer: i32,
  line_len: i32,
  inner: i32,
  lower_env: i32,
  scale: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read_write> hull_v: array<i32>;
@group(0) @binding(3) var<storage, read_write> hull_z: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
${WGSL_IS_NAN}
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let line: i32 = i32(gid.x);
  let num_lines: i32 = params.outer * params.inner;
  if (line >= num_lines || params.line_len <= 0) { return; }

  let l_blk: i32 = line % params.inner;
  let l_div: i32 = line / params.inner;
  let base: i32 = l_div * (params.line_len * params.inner) + l_blk;
  let sign_mul: f32 = select(-1.0, 1.0, params.lower_env != 0);
  let pinf: f32 = special_f32(0x7F800000u);
  let ninf: f32 = special_f32(0xFF800000u);

  var has_nan: bool = false;
  var has_ninf: bool = false;
  for (var q: i32 = 0; q < params.line_len; q = q + 1) {
    let fq: f32 = src[base + q * params.inner] * sign_mul;
    if (is_nan_f32(fq)) { has_nan = true; break; }
    if (fq == ninf) { has_ninf = true; }
  }
  if (has_nan) {
    let qnan: f32 = special_f32(0x7FC00000u);
    for (var q: i32 = 0; q < params.line_len; q = q + 1) {
      dst[base + q * params.inner] = qnan;
    }
    return;
  }
  if (has_ninf) {
    for (var q: i32 = 0; q < params.line_len; q = q + 1) {
      dst[base + q * params.inner] = ninf * sign_mul;
    }
    return;
  }
  if (params.scale == 0.0) {
    var best: f32 = pinf;
    for (var q: i32 = 0; q < params.line_len; q = q + 1) {
      best = min(best, src[base + q * params.inner] * sign_mul);
    }
    for (var q: i32 = 0; q < params.line_len; q = q + 1) {
      dst[base + q * params.inner] = best * sign_mul;
    }
    return;
  }

  let v_base: i32 = line * params.line_len;
  let z_base: i32 = line * (params.line_len + 1);
  var k: i32 = 0;
  var has_hull: bool = false;
  for (var q: i32 = 0; q < params.line_len; q = q + 1) {
    let fq: f32 = src[base + q * params.inner] * sign_mul;
    if (fq == pinf) { continue; }
    if (!has_hull) {
      hull_v[v_base] = q;
      hull_z[z_base] = ninf;
      hull_z[z_base + 1] = pinf;
      has_hull = true;
      k = 0;
    } else {
      var s: f32 = 0.0;
      loop {
        let pv: i32 = hull_v[v_base + k];
        let fp: f32 = src[base + pv * params.inner] * sign_mul;
        let dq: f32 = f32(q);
        let dp: f32 = f32(pv);
        s = 0.5 * ((dq + dp) + (fq - fp) / (params.scale * (dq - dp)));
        if (s > hull_z[z_base + k] || k == 0) { break; }
        k = k - 1;
      }
      if (s <= hull_z[z_base + k]) {
        hull_v[v_base] = q;
        hull_z[z_base] = ninf;
        hull_z[z_base + 1] = pinf;
      } else {
        k = k + 1;
        hull_v[v_base + k] = q;
        hull_z[z_base + k] = s;
        hull_z[z_base + k + 1] = pinf;
      }
    }
  }
  if (!has_hull) {
    for (var q: i32 = 0; q < params.line_len; q = q + 1) {
      dst[base + q * params.inner] = pinf * sign_mul;
    }
    return;
  }
  var idx_h: i32 = 0;
  for (var q: i32 = 0; q < params.line_len; q = q + 1) {
    let dq: f32 = f32(q);
    while (hull_z[z_base + idx_h + 1] < dq) {
      idx_h = idx_h + 1;
    }
    let pv: i32 = hull_v[v_base + idx_h];
    let diff: f32 = dq - f32(pv);
    let fp: f32 = src[base + pv * params.inner] * sign_mul;
    dst[base + q * params.inner] = (fp + params.scale * diff * diff) * sign_mul;
  }
}
`,
      };

    case 'integral':
      return {
        bindings: 3,
        uniformBytes: 16,
        workgroups: wgLines,
        wgsl: `
struct Params {
  outer: i32,
  line_len: i32,
  inner: i32,
  pad0: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let line: i32 = i32(gid.x);
  let num_lines: i32 = params.outer * params.inner;
  if (line >= num_lines || params.line_len <= 0) { return; }
  let base: i32 = (line / params.inner) * (params.line_len * params.inner) + (line % params.inner);
  var sum: f32 = 0.0;
  for (var q: i32 = 0; q < params.line_len; q = q + 1) {
    let idx: i32 = base + q * params.inner;
    sum = sum + src[idx];
    dst[idx] = sum;
  }
}
`,
      };

    case 'binaryPointwise':
      return {
        bindings: 4,
        uniformBytes: 16,
        workgroups: wg1d,
        wgsl: `
struct Params {
  pixels: u32,
  op_code: u32, // 0=sub, 1=mul, 2=div, 3=min, 4=max
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> other: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
${WGSL_IS_NAN}
${WGSL_POINTWISE_ENTRY}
  let a: f32 = src[i];
  let b: f32 = other[i];
  var res: f32 = 0.0;
  if (params.op_code == 0u) {
    res = a - b;
  } else if (params.op_code == 1u) {
    res = a * b;
  } else if (params.op_code == 2u) {
    res = a / b;
  } else {
    let qnan: f32 = special_f32(0x7FC00000u);
    let any_nan: bool = is_nan_f32(a) || is_nan_f32(b);
    let chosen: f32 = select(
      select(b, a, a > b),
      select(b, a, a < b),
      params.op_code == 3u
    );
    res = select(chosen, qnan, any_nan);
  }
  dst[i] = res;
}
`,
      };
  }
}

function makeGaussianHalfKernel(sigma: number, radius: number): Float32Array {
  const w = new Float32Array(radius + 1);
  w[0] = 1.0;
  let halfSum = 0.0;
  for (let k = 1; k <= radius; ++k) {
    const x = k / sigma;
    const v = Math.exp(-0.5 * x * x);
    w[k] = v;
    halfSum += v;
  }
  const sum = 1.0 + 2.0 * halfSum;
  for (let k = 0; k <= radius; ++k) {
    w[k] /= sum;
  }
  return w;
}

function makeYvvParams(sigma: number): Float32Array {
  const l0Re = Math.log(Math.hypot(1.4165, 1.00829));
  const l0Im = Math.atan2(1.00829, 1.4165);
  const l2 = Math.log(1.86543);
  const targetVar = sigma * sigma;

  const cMul = (ar: number, ai: number, br: number, bi: number): [number, number] => [
    ar * br - ai * bi,
    ar * bi + ai * br,
  ];
  const cDiv = (ar: number, ai: number, br: number, bi: number): [number, number] => {
    const d = br * br + bi * bi;
    return [(ar * br + ai * bi) / d, (ai * br - ar * bi) / d];
  };
  const cExp = (xr: number, xi: number): [number, number] => {
    const e = Math.exp(xr);
    return [e * Math.cos(xi), e * Math.sin(xi)];
  };

  let u = 2.0 / sigma;
  for (let iter = 0; iter < 14; ++iter) {
    const [p0r, p0i] = cExp(-u * l0Re, -u * l0Im);
    const p2 = Math.exp(-u * l2);
    const om0r = 1 - p0r;
    const om0i = -p0i;
    const om2 = 1 - p2;
    const [om0SqR, om0SqI] = cMul(om0r, om0i, om0r, om0i);
    const [t0R] = cDiv(2 * p0r, 2 * p0i, om0SqR, om0SqI);
    const variance = 2 * t0R + (2 * p2) / (om2 * om2);

    const [lp0r, lp0i] = cMul(l0Re, l0Im, p0r, p0i);
    const [numR, numI] = cMul(-2 * lp0r, -2 * lp0i, 1 + p0r, p0i);
    const [om0CubeR, om0CubeI] = cMul(om0SqR, om0SqI, om0r, om0i);
    const [dt0R] = cDiv(numR, numI, om0CubeR, om0CubeI);
    const dvar = 2 * dt0R + (-l2 * p2 * 2 * (1 + p2)) / (om2 * om2 * om2);
    if (Math.abs(dvar) <= 1e-30) break;
    const step = (variance - targetVar) / dvar;
    u -= step;
    if (u <= 1e-12) u = 1e-12;
    if (Math.abs(step) <= 1e-13 * u) break;
  }

  const [p0r, p0i] = cExp(-u * l0Re, -u * l0Im);
  const p2 = Math.exp(-u * l2);
  const p0Sq = p0r * p0r + p0i * p0i;
  const a1 = 2 * p0r + p2;
  const a2 = -(p0Sq + 2 * p0r * p2);
  const a3 = p0Sq * p2;
  const B = 1 - (a1 + a2 + a3);

  const A = [
    [a1, a2, a3],
    [1, 0, 0],
    [0, 1, 0],
  ];
  const a = [a1, a2, a3];
  const K = Array.from({ length: 9 }, () => new Float64Array(9));
  const rhs = new Float64Array(9);
  for (let c = 0; c < 3; ++c) {
    K[c][c] = 1;
    for (let k = 0; k < 3; ++k) {
      for (let j = 0; j < 3; ++j) K[c][k * 3 + j] -= a[k] * A[j][c];
    }
    rhs[c] = c === 0 ? B : 0;
    K[3 + c][3 + c] = 1;
    for (let j = 0; j < 3; ++j) K[3 + c][j] -= A[j][c];
    K[6 + c][6 + c] = 1;
    for (let j = 0; j < 3; ++j) K[6 + c][3 + j] -= A[j][c];
  }
  for (let col = 0; col < 9; ++col) {
    let piv = col;
    let best = Math.abs(K[col][col]);
    for (let row = col + 1; row < 9; ++row) {
      const val = Math.abs(K[row][col]);
      if (val > best) {
        best = val;
        piv = row;
      }
    }
    if (best <= 1e-30) break;
    if (piv !== col) {
      [K[col], K[piv]] = [K[piv], K[col]];
      [rhs[col], rhs[piv]] = [rhs[piv], rhs[col]];
    }
    const inv = 1 / K[col][col];
    for (let row = col + 1; row < 9; ++row) {
      const f = K[row][col] * inv;
      if (f === 0) continue;
      for (let c = col; c < 9; ++c) K[row][c] -= f * K[col][c];
      rhs[row] -= f * rhs[col];
    }
  }
  const M = new Float64Array(9);
  for (let row = 8; row >= 0; --row) {
    let sum = rhs[row];
    for (let c = row + 1; c < 9; ++c) sum -= K[row][c] * M[c];
    M[row] = Math.abs(K[row][row]) > 1e-30 ? sum / K[row][row] : 0;
  }

  const out = new Float32Array(14);
  out[0] = a1;
  out[1] = a2;
  out[2] = a3;
  out[3] = B;
  for (let i = 0; i < 9; ++i) out[4 + i] = M[i];
  out[13] = sigma;
  return out;
}

function alignBufferSize(bytes: number): number {
  const minBytes = Math.max(4, bytes);
  return (minBytes + 3) & ~3;
}

function toFloat32Upload(input: NDArray, allowDowncast: boolean): Float32Array {
  const n = input.data.length;
  if (input.dtype === 'float32') {
    return input.data as Float32Array;
  }
  if (input.dtype === 'float64' && !allowDowncast) {
    throw new WebGpuUnsupportedError('WebGPU backend does not support float64 without downcast');
  }
  const out = new Float32Array(n);
  const src = input.data as ArrayLike<number>;
  for (let i = 0; i < n; ++i) {
    out[i] = Number(src[i]);
  }
  return out;
}

export class WebGpuPipelineExecutor {
  readonly #device: WebGpuDeviceLike;
  readonly #allowFloat64Downcast: boolean;
  readonly #shaderCache = new Map<string, unknown>();
  readonly #pipelineCache = new Map<string, WebGpuComputePipelineLike>();
  #disposed = false;

  constructor(device: WebGpuDeviceLike, options: WebGpuExecutorOptions = {}) {
    if (!device) {
      throw new TypeError('WebGpuPipelineExecutor requires a WebGPU device');
    }
    this.#device = device;
    this.#allowFloat64Downcast = Boolean(options.allowFloat64Downcast);
  }

  static async create(options: WebGpuExecutorOptions = {}): Promise<WebGpuPipelineExecutor | null> {
    if (!(await webgpuAvailable())) {
      return null;
    }
    const gpu = (navigator as unknown as {
      gpu: {
        requestAdapter: () => Promise<{ requestDevice: () => Promise<WebGpuDeviceLike | null> } | null>;
      };
    }).gpu;
    try {
      const adapter = await gpu.requestAdapter();
      const device = adapter ? await adapter.requestDevice() : null;
      return device ? new WebGpuPipelineExecutor(device, options) : null;
    } catch {
      return null;
    }
  }

  get cachedPipelineCount(): number {
    return this.#pipelineCache.size;
  }

  dispose(): void {
    this.#shaderCache.clear();
    this.#pipelineCache.clear();
    this.#disposed = true;
  }

  #getPipeline(key: string, wgsl: string): WebGpuComputePipelineLike {
    const cached = this.#pipelineCache.get(key);
    if (cached) return cached;
    let mod = this.#shaderCache.get(key);
    if (!mod) {
      mod = this.#device.createShaderModule({ code: wgsl });
      this.#shaderCache.set(key, mod);
    }
    const pipeline = this.#device.createComputePipeline({
      layout: 'auto',
      compute: { module: mod, entryPoint: 'main' },
    });
    this.#pipelineCache.set(key, pipeline);
    return pipeline;
  }

  async run(
    stages: readonly WebGpuOpDesc[],
    input: NDArray,
    options: WebGpuExecutorOptions = {},
  ): Promise<NDArray> {
    if (this.#disposed) {
      throw new Error('WebGpuPipelineExecutor has been disposed');
    }
    const allowDowncast = options.allowFloat64Downcast ?? this.#allowFloat64Downcast;
    if (input.dtype === 'float64' && !allowDowncast) {
      throw new WebGpuUnsupportedError('WebGPU backend does not support float64 input without downcast');
    }
    if (input.dtype !== 'float32' && input.dtype !== 'uint8' && input.dtype !== 'bool' && input.dtype !== 'float64') {
      throw new WebGpuUnsupportedError(`WebGPU backend unsupported dtype: ${input.dtype}`);
    }

    const firstRgb = stages[0]?.op === 'rgb2gray';
    const spatialShape = firstRgb ? input.shape.slice(0, -1) : input.shape.slice();
    if (spatialShape.length < 1 || spatialShape.length > 2) {
      throw new WebGpuUnsupportedError('WebGPU backend supports 1D and 2D spatial shapes');
    }
    if (firstRgb && input.shape[input.shape.length - 1] !== 3) {
      throw new RangeError('rgb2gray requires 3 channels on the trailing axis');
    }
    const h = spatialShape.length === 1 ? 1 : spatialShape[0];
    const w = spatialShape.length === 1 ? spatialShape[0] : spatialShape[1];
    const pixels = h * w;
    if (pixels <= 0) {
      throw new RangeError('WebGPU backend requires nonempty arrays');
    }

    // Validate all stages upfront before allocating device buffers.
    let curDType: DTypeName = input.dtype === 'float64' ? 'float32' : input.dtype;
    for (let idx = 0; idx < stages.length; ++idx) {
      const s = stages[idx];
      if (s.op === 'rgb2gray' && idx !== 0) {
        throw new WebGpuUnsupportedError('rgb2gray is only supported as the first stage');
      }
      if ((s.op === 'float64' || s.op === 'integral') && !allowDowncast) {
        throw new WebGpuUnsupportedError(`WebGPU op "${s.op}" requires float64 (enable allowFloat64Downcast for f32 fallback)`);
      }
      if (s.op === 'remap') {
        if ((s.mapY.dtype === 'float64' || s.mapX.dtype === 'float64') && !allowDowncast) {
          throw new WebGpuUnsupportedError('WebGPU remap with float64 maps requires allowFloat64Downcast');
        }
        const order = s.order ?? 1;
        if (order !== 0 && order !== 1) {
          throw new WebGpuUnsupportedError('WebGPU remap supports order 0 or 1');
        }
      }
      if (s.op === 'binaryPointwise') {
        if (s.other.dtype === 'float64' && !allowDowncast) {
          throw new WebGpuUnsupportedError('WebGPU binaryPointwise with float64 operand requires allowFloat64Downcast');
        }
      }
      if (s.op === 'gaussian' && s.precision === 'precise' && !allowDowncast) {
        throw new WebGpuUnsupportedError('WebGPU gaussian requires precision="fast" or allowFloat64Downcast');
      }
      if (s.op === 'greater') {
        curDType = 'bool';
      } else if (s.op === 'float32' || s.op === 'float64' || s.op === 'integral' ||
                 s.op === 'rgb2gray' || s.op === 'gaussian' || s.op === 'sobel' ||
                 s.op === 'prewitt' || s.op === 'scharr' || s.op === 'boxFilter' ||
                 s.op === 'iirGaussian' || s.op === 'parabolicEnvelope' ||
                 s.op === 'binaryPointwise' || s.op === 'scale' || s.op === 'add' || s.op === 'clamp') {
        curDType = 'float32';
      }
    }

    const limits = this.#device.limits;
    const groupLimit = limits?.maxComputeWorkgroupsPerDimension ?? DEFAULT_MAX_WORKGROUPS;
    const slotBytes = Math.max(input.data.length, pixels) * 4;
    if (slotBytes > (limits?.maxStorageBufferBindingSize ?? Infinity)) {
      throw new WebGpuUnsupportedError('WebGPU image exceeds maxStorageBufferBindingSize');
    }
    const tempBuffers: WebGpuBufferLike[] = [];
    let ping = this.#device.createBuffer({
      size: slotBytes,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC | GPU_USAGE.COPY_DST,
    });
    let pong = this.#device.createBuffer({
      size: slotBytes,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC | GPU_USAGE.COPY_DST,
    });
    tempBuffers.push(ping, pong);

    const upload = toFloat32Upload(input, allowDowncast);
    this.#device.queue.writeBuffer(ping, 0, upload);

    const encoder = this.#device.createCommandEncoder();
    let trackDType: DTypeName = input.dtype === 'float64' ? 'float32' : input.dtype;

    const addUniform = (data: ArrayBufferView): WebGpuBufferLike => {
      const buf = this.#device.createBuffer({
        size: alignBufferSize(Math.max(16, data.byteLength)),
        usage: GPU_USAGE.UNIFORM | GPU_USAGE.COPY_DST,
      });
      tempBuffers.push(buf);
      this.#device.queue.writeBuffer(buf, 0, data);
      return buf;
    };

    const addStorage = (data: ArrayBufferView | null, byteSize: number): WebGpuBufferLike => {
      const buf = this.#device.createBuffer({
        size: alignBufferSize(byteSize),
        usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
      });
      tempBuffers.push(buf);
      if (data) {
        this.#device.queue.writeBuffer(buf, 0, data);
      }
      return buf;
    };

    const dispatch = (
      key: string,
      spec: WgslShaderSpec,
      buffers: WebGpuBufferLike[],
    ) => {
      const [gx, gy, gz] = spec.workgroups(h, w, groupLimit);
      if (gx > groupLimit || gy > groupLimit || gz > groupLimit) {
        throw new WebGpuUnsupportedError('WebGPU dispatch exceeds maxComputeWorkgroupsPerDimension');
      }
      const pipeline = this.#getPipeline(key, spec.wgsl);
      const bg = this.#device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(gx, gy, gz);
      pass.end();
    };

    try {
      for (const stage of stages) {
        const spec = generatePipelineOpWgsl(stage);
        switch (stage.op) {
          case 'rgb2gray': {
            const u = new ArrayBuffer(16);
            new Uint32Array(u, 0, 1)[0] = pixels;
            new Float32Array(u, 4, 1)[0] = input.dtype === 'uint8' ? 1 / 255 : 1;
            const uBuf = addUniform(new Uint8Array(u));
            dispatch('rgb2gray', spec, [ping, pong, uBuf]);
            [ping, pong] = [pong, ping];
            trackDType = 'float32';
            break;
          }
          case 'sobel':
          case 'prewitt':
          case 'scharr': {
            const u = new ArrayBuffer(16);
            const i32 = new Int32Array(u, 0, 2);
            const f32 = new Float32Array(u, 8, 2);
            i32[0] = h;
            i32[1] = w;
            f32[0] = stage.op === 'sobel' ? 0.25 : stage.op === 'prewitt' ? 1 / 3 : 3 / 16;
            f32[1] = stage.op === 'sobel' ? 0.5 : stage.op === 'prewitt' ? 1 / 3 : 10 / 16;
            const uBuf = addUniform(new Uint8Array(u));
            dispatch('gradient', spec, [ping, pong, uBuf]);
            [ping, pong] = [pong, ping];
            trackDType = 'float32';
            break;
          }
          case 'gaussian': {
            const sigma = stage.sigma ?? 1;
            const truncate = stage.truncate ?? 4;
            const radius = sigma <= 1e-15 ? 0 : Math.floor(sigma * truncate + 0.5);
            if (radius > 0) {
              const weights = makeGaussianHalfKernel(sigma, radius);
              const wBuf = addStorage(weights, weights.byteLength);
              const refl = (stage.mode ?? 'nearest') === 'reflect' ? 1 : 0;
              for (const axis of [1, 0]) {
                const u = new ArrayBuffer(32);
                const i32 = new Int32Array(u, 0, 4);
                const u32 = new Uint32Array(u, 16, 1);
                i32[0] = h;
                i32[1] = w;
                i32[2] = axis;
                i32[3] = radius;
                u32[0] = refl;
                const uBuf = addUniform(new Uint8Array(u));
                dispatch('gaussian', spec, [ping, pong, wBuf, uBuf]);
                [ping, pong] = [pong, ping];
              }
            }
            trackDType = 'float32';
            break;
          }
          case 'boxFilter': {
            const radius = Math.floor(stage.radius ?? 1);
            if (radius > 0) {
              const refl = (stage.mode ?? 'nearest') === 'reflect' ? 1 : 0;
              const axes = h > 1 && w > 1 ? [0, 1] : h > 1 ? [0] : [1];
              for (const axis of axes) {
                const u = new ArrayBuffer(32);
                const i32 = new Int32Array(u, 0, 4);
                const u32 = new Uint32Array(u, 16, 1);
                i32[0] = h;
                i32[1] = w;
                i32[2] = axis;
                i32[3] = radius;
                u32[0] = refl;
                const uBuf = addUniform(new Uint8Array(u));
                dispatch('boxFilter', spec, [ping, pong, uBuf]);
                [ping, pong] = [pong, ping];
              }
            }
            trackDType = 'float32';
            break;
          }
          case 'iirGaussian': {
            const sigma = stage.sigma ?? 1;
            if (sigma > 0) {
              const yvv = makeYvvParams(sigma);
              const yvvBuf = addStorage(yvv, yvv.byteLength);
              const scratchBuf = addStorage(null, pixels * 2 * 4);
              const axes = h > 1 && w > 1 ? [1, 0] : h > 1 ? [0] : [1];
              for (const axis of axes) {
                const u = new Int32Array([h, w, axis, 0]);
                const uBuf = addUniform(u);
                dispatch('iirGaussian', spec, [ping, pong, scratchBuf, yvvBuf, uBuf]);
                [ping, pong] = [pong, ping];
              }
            }
            trackDType = 'float32';
            break;
          }
          case 'remap': {
            const myBuf = addStorage(toFloat32Upload(stage.mapY, allowDowncast), pixels * 4);
            const mxBuf = addStorage(toFloat32Upload(stage.mapX, allowDowncast), pixels * 4);
            const u = new ArrayBuffer(32);
            const i32 = new Int32Array(u, 0, 3);
            const u32 = new Uint32Array(u, 12, 1);
            const f32 = new Float32Array(u, 16, 1);
            i32[0] = h;
            i32[1] = w;
            i32[2] = (stage.order ?? 1) | 0;
            u32[0] = (stage.mode ?? 'nearest') === 'reflect' ? 1 : 0;
            f32[0] = stage.cval ?? 0;
            const uBuf = addUniform(new Uint8Array(u));
            dispatch('remap', spec, [ping, myBuf, mxBuf, pong, uBuf]);
            [ping, pong] = [pong, ping];
            break;
          }
          case 'parabolicEnvelope': {
            const scale = stage.scale ?? 1;
            const lower = stage.lower ?? true ? 1 : 0;
            const maxLines = Math.max(h, w);
            const vBuf = addStorage(null, pixels * 4);
            const zBuf = addStorage(null, (pixels + maxLines) * 4);
            const passes: Array<[number, number, number]> = [];
            if (w > 1 || h === 1) passes.push([h, w, 1]);
            if (h > 1) passes.push([1, h, w]);
            for (const [outer, lineLen, inner] of passes) {
              const u = new ArrayBuffer(32);
              const i32 = new Int32Array(u, 0, 4);
              const f32 = new Float32Array(u, 16, 1);
              i32[0] = outer;
              i32[1] = lineLen;
              i32[2] = inner;
              i32[3] = lower;
              f32[0] = scale;
              const uBuf = addUniform(new Uint8Array(u));
              dispatch('parabolicEnvelope', spec, [ping, pong, vBuf, zBuf, uBuf]);
              [ping, pong] = [pong, ping];
            }
            trackDType = 'float32';
            break;
          }
          case 'integral': {
            const passes: Array<[number, number, number]> = [];
            if (h > 1) passes.push([1, h, w]);
            if (w > 1 || h === 1) passes.push([h, w, 1]);
            for (const [outer, lineLen, inner] of passes) {
              const u = new Int32Array([outer, lineLen, inner, 0]);
              const uBuf = addUniform(u);
              dispatch('integral', spec, [ping, pong, uBuf]);
              [ping, pong] = [pong, ping];
            }
            trackDType = 'float32';
            break;
          }
          case 'binaryPointwise': {
            const opMap: Record<WebGpuBinaryOp, number> = { sub: 0, mul: 1, div: 2, min: 3, max: 4 };
            const otherBuf = addStorage(toFloat32Upload(stage.other, allowDowncast), pixels * 4);
            const u = new Uint32Array([pixels, opMap[stage.binaryOp ?? 'sub'], 0, 0]);
            const uBuf = addUniform(u);
            dispatch('binaryPointwise', spec, [ping, otherBuf, pong, uBuf]);
            [ping, pong] = [pong, ping];
            trackDType = 'float32';
            break;
          }
          case 'float32':
          case 'float64': {
            const u = new Uint32Array([pixels, 0, 0, 0]);
            const uBuf = addUniform(u);
            dispatch(stage.op, spec, [ping, pong, uBuf]);
            [ping, pong] = [pong, ping];
            trackDType = 'float32';
            break;
          }
          case 'scale':
          case 'add': {
            const u = new ArrayBuffer(16);
            new Uint32Array(u, 0, 1)[0] = pixels;
            new Float32Array(u, 4, 1)[0] = stage.value;
            const uBuf = addUniform(new Uint8Array(u));
            dispatch(stage.op, spec, [ping, pong, uBuf]);
            [ping, pong] = [pong, ping];
            break;
          }
          case 'clamp': {
            const u = new Uint32Array([pixels, 0, 0, 0]);
            const uBuf = addUniform(u);
            dispatch('clamp', spec, [ping, pong, uBuf]);
            [ping, pong] = [pong, ping];
            break;
          }
          case 'greater': {
            const u = new Uint32Array(4);
            u[0] = pixels;
            const f32 = new Float32Array(u.buffer);
            f32[1] = stage.threshold;
            // For an f32 pixel, x > t iff x > floor_f32(t). If nearest
            // rounded up, step down one f32 (also handles -0 and +infinity).
            if (f32[1] > stage.threshold) u[1] += stage.threshold < 0 ? 1 : -1;
            const uBuf = addUniform(u);
            dispatch('greater', spec, [ping, pong, uBuf]);
            [ping, pong] = [pong, ping];
            trackDType = 'bool';
            break;
          }
          case 'invert': {
            const modeCode = trackDType === 'uint8' ? 1 : trackDType === 'bool' ? 2 : 0;
            const u = new Uint32Array([pixels, modeCode, 0, 0]);
            const uBuf = addUniform(u);
            dispatch('invert', spec, [ping, pong, uBuf]);
            [ping, pong] = [pong, ping];
            break;
          }
        }
      }

      const outByteLength = alignBufferSize(pixels * 4);
      const readback = this.#device.createBuffer({
        size: outByteLength,
        usage: GPU_USAGE.MAP_READ | GPU_USAGE.COPY_DST,
      });
      tempBuffers.push(readback);
      encoder.copyBufferToBuffer(ping, 0, readback, 0, outByteLength);
      this.#device.queue.submit([encoder.finish()]);

      if (typeof readback.mapAsync !== 'function' || typeof readback.getMappedRange !== 'function') {
        throw new WebGpuUnsupportedError('WebGPU staging buffer does not support mapAsync/getMappedRange');
      }
      await readback.mapAsync(GPU_MAP_MODE_READ, 0, outByteLength);
      const mapped = readback.getMappedRange(0, outByteLength);
      let result: NDArray;
      if (trackDType === 'bool') {
        const bytes = new Uint8Array(pixels);
        const floats = new Float32Array(mapped, 0, pixels);
        for (let i = 0; i < pixels; ++i) {
          bytes[i] = floats[i] > 0.5 ? 1 : 0;
        }
        result = new NDArray(bytes, spatialShape, 'bool');
      } else if (trackDType === 'uint8') {
        const floats = new Float32Array(mapped, 0, pixels);
        const bytes = new Uint8Array(pixels);
        for (let i = 0; i < pixels; ++i) {
          bytes[i] = Math.max(0, Math.min(255, Math.round(floats[i])));
        }
        result = new NDArray(bytes, spatialShape, 'uint8');
      } else {
        const out = new Float32Array(mapped.slice(0, pixels * 4), 0, pixels);
        result = new NDArray(out, spatialShape, 'float32');
      }
      readback.unmap?.();
      return result;
    } finally {
      for (const buf of tempBuffers) {
        buf.destroy?.();
      }
    }
  }
}

export async function runPipelineWebGpu(
  stages: readonly WebGpuOpDesc[],
  input: NDArray,
  device?: unknown,
  options: WebGpuExecutorOptions = {},
): Promise<NDArray | null> {
  if (!stages.length) {
    return null;
  }
  try {
    let executor: WebGpuPipelineExecutor | null;
    if (device !== undefined) {
      if (!device || typeof device !== 'object') {
        return null;
      }
      executor = new WebGpuPipelineExecutor(device as WebGpuDeviceLike, options);
    } else {
      executor = await WebGpuPipelineExecutor.create(options);
    }
    if (!executor) {
      return null;
    }
    try {
      return await executor.run(stages, input, options);
    } finally {
      executor.dispose();
    }
  } catch (err) {
    if (err instanceof WebGpuUnsupportedError) {
      return null;
    }
    throw err;
  }
}
