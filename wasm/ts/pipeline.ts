import { getNodeBuiltin } from './helpers.js';
import {
  HeapNDArray, NDArray, allocatedHeapStorage, asNDArray, codeToDType, createWasmCaller,
  dtypeToCode, hasOriginalArrayLayout,
} from './ndarray.js';
import type { NDArrayInput } from './ndarray.js';
import {
  WebGpuUnsupportedError,
  runPipelineWebGpu,
  type WebGpuOpDesc,
} from './pipeline_webgpu.js';
import type { SlimCVWasmModule } from './types.js';

declare const nodeValue: unique symbol;
/** A typed reference to one value in a specific pipeline. */
export interface PipelineNode<T = unknown> { readonly [nodeValue]: T }

class Reference<T> implements PipelineNode<T> {
  declare readonly [nodeValue]: T;
  constructor(readonly owner: symbol, readonly index: number) { Object.freeze(this); }
}

function nodeIndex(owner: symbol, node: unknown): number {
  if (!(node instanceof Reference) || node.owner !== owner) {
    throw new TypeError('Expected a node from this pipeline');
  }
  return node.index;
}

declare const dynamicInput: unique symbol;
interface DynamicInput extends PipelineNode { readonly [dynamicInput]: true }
type Callable = (...args: never[]) => unknown;
type Argument<T> = T | DynamicInput | PipelineNode<T> | (T extends NDArray | HeapNDArray | ArrayBufferView | Callable
  ? never : T extends object ? ArgumentsOf<T> : never);
type ArgumentsOf<T> = { [K in keyof T]: Argument<T[K]> };
type Output<N> = N extends PipelineNode<infer T> ? T : never;
type Outputs<N extends PipelineNode[]> = N extends [PipelineNode<infer T>] ? T : { [K in keyof N]: Output<N[K]> };
type ImageNode = PipelineNode<NDArrayInput> | DynamicInput;
type Literal = number | bigint | string | symbol | boolean | null | undefined;
type Mode = 'nearest' | 'reflect';
export type GaussianPrecision = 'precise' | 'fast';
export type PipelineBinaryOp = 'sub' | 'mul' | 'div' | 'min' | 'max';
export type PipelineBackend = 'auto' | 'cpu' | 'webgpu';

export interface PipelineRunAsyncOptions {
  backend?: PipelineBackend;
  device?: unknown;
  allowFloat64Downcast?: boolean;
}

type RecordedStageNode =
  | { kind: 'stage'; parentId: number; op: WebGpuOpDesc }
  | { kind: 'remap'; parentId: number; mapY: NDArrayInput; mapX: NDArrayInput; order: number; mode: Mode; cval: number }
  | { kind: 'binaryPointwise'; parentId: number; other: NDArrayInput; binaryOp: PipelineBinaryOp };

type RecordedNode =
  | { kind: 'input' }
  | { kind: 'nonWebGpu' }
  | RecordedStageNode;

interface CompiledWebGpuMeta {
  readonly inputCount: number;
  readonly chains: readonly RecordedStageNode[][] | null;
}

function buildTransformWebGpuOp(
  name: string,
  parameter: number,
  mode: Mode,
  truncate: number,
  fast: boolean,
): WebGpuOpDesc | null {
  switch (name) {
    case 'rgb2gray': return { op: 'rgb2gray' };
    case 'gaussian': return { op: 'gaussian', sigma: parameter, mode, truncate, precision: fast ? 'fast' : 'precise' };
    case 'sobel': return { op: 'sobel' };
    case 'prewitt': return { op: 'prewitt' };
    case 'scharr': return { op: 'scharr' };
    case 'float32': return { op: 'float32' };
    case 'float64': return { op: 'float64' };
    case 'scale': return { op: 'scale', value: parameter };
    case 'add': return { op: 'add', value: parameter };
    case 'clamp': return { op: 'clamp' };
    case 'greater': return { op: 'greater', threshold: parameter };
    case 'invert': return { op: 'invert' };
    default: return null;
  }
}

function isContiguousNDArray(arr: NDArray): boolean {
  if (!hasOriginalArrayLayout(arr)) return false;
  let expected = 1;
  for (let i = arr.shape.length - 1; i >= 0; --i) {
    if (arr.strides[i] !== expected) return false;
    expected *= arr.shape[i];
  }
  return true;
}

function normalizeAsyncInputs(inputs: unknown, inputCount: number): unknown[] {
  if (inputs === undefined && inputCount === 0) return [];
  if (!Array.isArray(inputs)) return [inputs];
  if (inputCount === 1 && inputs.length !== 1) return [inputs];
  return inputs;
}

function resolveWebGpuChains(chains: readonly RecordedStageNode[][]): WebGpuOpDesc[][] | null {
  const out: WebGpuOpDesc[][] = [];
  for (const chain of chains) {
    const ops: WebGpuOpDesc[] = [];
    for (const node of chain) {
      if (node.kind === 'stage') {
        ops.push(node.op);
      } else if (node.kind === 'remap') {
        try {
          ops.push({
            op: 'remap',
            mapY: asNDArray(node.mapY),
            mapX: asNDArray(node.mapX),
            order: node.order,
            mode: node.mode,
            cval: node.cval,
          });
        } catch {
          return null;
        }
      } else {
        try {
          ops.push({
            op: 'binaryPointwise',
            other: asNDArray(node.other),
            binaryOp: node.binaryOp,
          });
        } catch {
          return null;
        }
      }
    }
    out.push(ops);
  }
  return out;
}

// Discover references once. Only containers on a path to a node are rebuilt;
// constants retain identity. Reverse edges preserve shared/cyclic option objects.
function capture(owner: symbol, args: unknown[]) {
  if (args.every(arg => arg instanceof Reference)) {
    return { nested: 0, ids: args.map(arg => nodeIndex(owner, arg)), resolve: (values: unknown[]) => values };
  }
  const parents = new Map<object, object[]>();
  const dynamic = new Map<object, number>();
  function mark(source: object) {
    if (dynamic.has(source)) return;
    dynamic.set(source, dynamic.size);
    for (const parent of parents.get(source)!) mark(parent);
  }
  function visit(source: object, parent?: object) {
    const seen = parents.get(source);
    if (seen) {
      seen.push(parent!);
      if (dynamic.has(source)) mark(parent!);
      return;
    }
    parents.set(source, parent ? [parent] : []);
    for (const key of Reflect.ownKeys(source)) {
      const value = Object.getOwnPropertyDescriptor(source, key)!.value;
      if (value instanceof Reference) {
        mark(source);
      } else if (value !== null && typeof value === 'object') {
        const proto = Object.getPrototypeOf(value);
        if (proto === Object.prototype || proto === null || Array.isArray(value)) visit(value, source);
      }
    }
  }
  visit(args);
  const ids: number[] = [];
  if (!dynamic.size) return { nested: 0, ids, resolve: () => args };
  if (dynamic.size === 1) {
    const slots: number[] = [];
    args.forEach((arg, i) => {
      if (arg instanceof Reference) {
        ids.push(nodeIndex(owner, arg));
        slots.push(i);
      }
    });
    return { nested: 0, ids, resolve(values: unknown[]) {
      const resolved = args.slice();
      for (let i = 0; i < slots.length; ++i) resolved[slots[i]] = values[i];
      return resolved;
    } };
  }
  const root = dynamic.get(args)!;
  const templates = Array.from(dynamic.keys(), source => {
    const props: PropertyDescriptorMap = Object.getOwnPropertyDescriptors(source);
    const slots: { key: PropertyKey; node?: number; nested?: number }[] = [];
    for (const key of Reflect.ownKeys(props)) {
      const value = props[key].value;
      if (value instanceof Reference) slots.push({ key, node: ids.push(nodeIndex(owner, value)) - 1 });
      else if (dynamic.has(value)) slots.push({ key, nested: dynamic.get(value) });
    }
    return { array: Array.isArray(source), proto: Object.getPrototypeOf(source), props, slots };
  });
  let nested = 0;
  for (const slot of templates[root].slots) {
    if (slot.nested !== undefined) nested |= 1 << Number(slot.key);
  }
  return { ids, nested: nested >>> 0, resolve(values: unknown[]): unknown[] {
    const copies = templates.map(t => t.array ? [] : Object.create(t.proto));
    templates.forEach((t, i) => {
      const props = { ...t.props };
      for (const { key, node, nested } of t.slots) {
        props[key] = { ...props[key], value: node === undefined ? copies[nested!] : values[node] };
      }
      Object.defineProperties(copies[i], props);
    });
    return copies[root];
  } };
}

// All JS calls from the native scheduler use this boundary. In particular, a
// callback throwing undefined must remain distinguishable from returning it.
function guarded<A extends unknown[]>(fn: (...args: A) => unknown) {
  return (...args: A): [boolean, unknown] => {
    try { return [true, fn(...args)]; }
    catch (error) { return [false, error]; }
  };
}

function signature(values: unknown[]): string {
  return values.map(value => {
    if (value instanceof NDArray || value instanceof HeapNDArray) return `${value.dtype}[${value.shape.join(',')}]`;
    if (ArrayBuffer.isView(value)) return `${value.constructor.name}[${value.byteLength}]`;
    if (Array.isArray(value)) return `array[${value.length}]`;
    return value === null ? 'null' : typeof value;
  }).join(';');
}

// Capture identities before exposing the module objects. Aliases of one function
// (e.g. nested rank modules) share the shortest public path.
function moduleNames(modules: object) {
  const names = new WeakMap<Callable, string>();
  function visit(group: object, prefix: string) {
    for (const key of Object.keys(group)) {
      const value = Object.getOwnPropertyDescriptor(group, key)!.value;
      const path = prefix + key;
      if (typeof value === 'function') {
        const prior = names.get(value);
        if (!prior || path.length < prior.length) names.set(value, path);
      } else if (value !== null && typeof value === 'object' && Object.getPrototypeOf(value) === Object.prototype) {
        visit(value, `${path}.`);
      }
    }
  }
  visit(modules, '');
  return names;
}

const typedArray = Object.getPrototypeOf(Uint8Array.prototype);
const typedArrayTag = Object.getOwnPropertyDescriptor(typedArray, Symbol.toStringTag)!.get!;
const typedBuffer = Object.getOwnPropertyDescriptor(typedArray, 'buffer')!.get!;
const typedByteOffset = Object.getOwnPropertyDescriptor(typedArray, 'byteOffset')!.get!;
const typedByteLength = Object.getOwnPropertyDescriptor(typedArray, 'byteLength')!.get!;
const resizable = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'resizable')?.get;
const immutable = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'immutable')?.get;
const isProxy = getNodeBuiltin('util')?.types?.isProxy;

// The eager SDK still receives the original arguments. Inspect only own data
// properties of ordinary arrays; conversion, getters and errors belong to it.
function catalogImage(image: unknown) {
  if (!hasOriginalArrayLayout(image) || Reflect.ownKeys(image).length !== 4) return;
  const dtype = Object.getOwnPropertyDescriptor(image, 'dtype')?.value;
  if (dtype !== 'bool' && dtype !== 'uint8' && dtype !== 'float32' && dtype !== 'float64') return;
  const data = Object.getOwnPropertyDescriptor(image, 'data')?.value;
  const storage = dtype === 'float32' ? Float32Array : dtype === 'float64' ? Float64Array : Uint8Array;
  if (!ArrayBuffer.isView(data) || Object.getPrototypeOf(data) !== storage.prototype ||
      typedArrayTag.call(data) !== storage.name || Object.hasOwn(data, 'buffer') ||
      Object.hasOwn(data, 'byteLength') || Object.hasOwn(data, 'byteOffset') || Object.hasOwn(data, 'length')) return;
  const { buffer, byteLength } = data;
  if (Object.getPrototypeOf(buffer) !== ArrayBuffer.prototype || Object.hasOwn(buffer, 'byteLength') ||
      resizable?.call(buffer) || immutable?.call(buffer) || data.byteOffset !== 0 || byteLength !== buffer.byteLength ||
      !byteLength || byteLength > 0x7fffffff) return;

  const { shape, strides } = image;
  const rank = shape.length;
  if (rank < 1 || rank > 5 || strides.length !== rank ||
      Object.getPrototypeOf(shape) !== Array.prototype || Object.getPrototypeOf(strides) !== Array.prototype ||
      Reflect.ownKeys(shape).length !== rank + 1 || Reflect.ownKeys(strides).length !== rank + 1) return;
  let size = 1;
  for (let i = rank - 1; i >= 0; --i) {
    const extent = Object.getOwnPropertyDescriptor(shape, i)?.value;
    if (!Number.isSafeInteger(extent) || extent <= 0 ||
        Object.getOwnPropertyDescriptor(strides, i)?.value !== size) return;
    size *= extent;
  }
  if (size * storage.BYTES_PER_ELEMENT !== byteLength) return;
  return image;
}

interface CatalogOptions { required: boolean; first: string; second: string }

function catalogKey(values: unknown[], fields: Float64Array, shapes: number, options?: CatalogOptions) {
  if (options) {
    const last = values.at(-1);
    if (last !== null && typeof last === 'object' && !Array.isArray(last)) {
      if (isProxy?.(last)) return;
      const proto = Object.getPrototypeOf(last);
      if (proto !== Object.prototype && proto !== null) return;
      const count = Reflect.ownKeys(last).length;
      const first = Object.getOwnPropertyDescriptor(last, options.first);
      if (!first || !('value' in first) || count > 2) return;
      // Never pass reconstructed options to the SDK. Extra properties,
      // getters, missing intermediate slots and output buffers stay ordered.
      values = values.slice(0, -1);
      values.push(first.value);
      if (count === 2) {
        const second = options.second && Object.getOwnPropertyDescriptor(last, options.second);
        if (!second || !('value' in second)) return;
        values.push(second.value);
      }
    } else if (options.required) return;
  }
  fields[fields.length - 1] = values.length;
  let key = '';
  for (let i = 0; i < values.length; ++i) {
    const value = values[i], base = i * 7; // tag, length and up to five raw axes
    if (i) key += ';';
    if (typeof value === 'number' && Number.isFinite(value)) {
      fields[base] = -1;
      fields[base + 1] = value;
      fields[base + 2] = Number.isSafeInteger(value) ? 1 : 0;
      key += Object.is(value, -0) ? '-0' : String(value);
    } else if ((shapes & (1 << i)) && Array.isArray(value)) {
      if (isProxy?.(value) || Object.getPrototypeOf(value) !== Array.prototype ||
          !value.length || value.length > 4 || Reflect.ownKeys(value).length !== value.length + 1) return;
      fields[base] = -2;
      fields[base + 1] = value.length;
      key += 'shape[';
      for (let j = 0; j < value.length; ++j) {
        const x = Object.getOwnPropertyDescriptor(value, j)?.value;
        if (!Number.isFinite(x)) return;
        if (!Number.isSafeInteger(x) || x <= 0 || x > 0x7fffffff) fields[base] = -3;
        fields[base + 2 + j] = x;
        if (j) key += ',';
        key += Object.is(x, -0) ? '-0' : String(x);
      }
      key += ']';
    } else {
      const image = catalogImage(value);
      if (!image) return;
      const { dtype, shape } = image;
      fields[base] = dtypeToCode(dtype);
      fields[base + 1] = shape.length;
      key += `${dtype}[`;
      for (let j = 0; j < shape.length; ++j) {
        fields[base + 2 + j] = shape[j];
        if (j) key += ',';
        key += shape[j];
      }
      key += ']';
    }
  }
  return key;
}

function importImage(mod: SlimCVWasmModule, input: NDArrayInput, fields: Uint32Array,
                     output: boolean, rgb: boolean, batch = false) {
  const allocation = allocatedHeapStorage(input);
  if (batch && (allocation ? allocation.module !== mod : !catalogImage(input))) return;
  if (output && allocation?.module !== mod) {
    throw new TypeError('runInto output must be a non-disposed HeapNDArray allocated by this SDK');
  }
  // A flat typed view is a 1D source, including when it aliases a heap
  // destination. NDArray.from would copy it before the overlap check.
  if (input instanceof Uint8ClampedArray) input = new Uint8Array(input.buffer, input.byteOffset, input.length);
  const image = input instanceof HeapNDArray || input instanceof NDArray ? input :
    input instanceof Uint8Array || input instanceof Float32Array || input instanceof Float64Array
      ? new NDArray(input, [input.length], input instanceof Uint8Array ? 'uint8' :
        input instanceof Float32Array ? 'float32' : 'float64')
      : asNDArray(input);
  const { shape, strides, dtype } = image;
  const rank = shape.length;
  if (!Number.isSafeInteger(rank) || rank < (rgb ? 2 : 1) || rank > (rgb ? 5 : 4)) {
    throw new RangeError(rgb ? 'rgb2gray requires a shape with 1–4 spatial axes and a channel axis' :
      'Pipeline image shape must have 1–4 spatial axes');
  }
  const spatial = rgb ? rank - 1 : rank;
  if (strides.length !== rank) throw new RangeError('Pipeline image must be contiguous');
  let size = 1;
  for (let i = rank - 1; i >= 0; --i) {
    const extent = shape[i];
    if (!Number.isSafeInteger(extent) || extent <= 0 || strides[i] !== size) {
      throw new RangeError('Pipeline image must be nonempty and contiguous');
    }
    if (i === spatial) {
      if (extent !== 3) throw new RangeError('rgb2gray requires three channels on the final axis');
    } else {
      fields[3 + i] = extent;
    }
    size *= extent;
  }
  const storage = dtype === 'float32' ? Float32Array : dtype === 'float64' ? Float64Array :
    dtype === 'uint8' || dtype === 'bool' ? Uint8Array : undefined;
  if (!storage) throw new TypeError('Pipeline image dtype must be uint8, float32, float64 or bool');
  const byteLength = size * storage.BYTES_PER_ELEMENT;
  if (byteLength > 0x7fffffff) throw new RangeError('Pipeline image is too large');
  let ptr: number, bytes: Uint8Array | null = null;
  if (allocation?.module === mod) {
    ptr = allocation.ptr;
    if (!ptr || byteLength !== allocation.byteLength || ptr + byteLength > mod.HEAPU8.byteLength) {
      throw new RangeError('Pipeline heap array shape does not match its allocation');
    }
  } else {
    const { data } = image;
    if (!ArrayBuffer.isView(data) || typedArrayTag.call(data) !== storage.name ||
        Object.hasOwn(data, 'byteLength') || Object.hasOwn(data, 'buffer') || Object.hasOwn(data, 'byteOffset') ||
        byteLength !== typedByteLength.call(data)) throw new TypeError('Pipeline image storage must match its shape and dtype');
    const buffer = typedBuffer.call(data), offset = typedByteOffset.call(data);
    ptr = buffer === mod.HEAPU8.buffer ? offset : 0;
    if (!ptr) bytes = new Uint8Array(buffer, offset, byteLength);
  }
  fields[0] = ptr;
  fields[1] = dtypeToCode(dtype);
  fields[2] = spatial;
  return bytes;
}

function exportImage(mod: SlimCVWasmModule, ptr: number, shape: Uint32Array, size: number, code: number) {
  // Fetch the current heap only after the engine's allocations. Never expose a
  // view into native result storage, which is released after this conversion.
  const dtype = codeToDType(code);
  const heap = dtype === 'float64' ? mod.HEAPF64 : dtype === 'float32' ? mod.HEAPF32 : mod.HEAPU8;
  const start = ptr / heap.BYTES_PER_ELEMENT;
  return new NDArray(heap.slice(start, start + size), Array.from(shape), dtype);
}

interface Handle { delete(): void }
interface NativePlan extends Handle {
  run(inputs: unknown[]): unknown[] | { error: unknown };
  runInto(out: HeapNDArray, inputs: NDArrayInput[]): undefined | { error: unknown };
  explain(): string;
}
type Callback = (values: unknown[]) => [boolean, unknown];
type CatalogCheck = (...args: Parameters<typeof catalogKey>) => [boolean, unknown];
interface NativePipeline extends Handle {
  input(): number;
  constant(value: Literal): number;
  call(name: string, deps: number[], fn: Callback, pure: boolean): number;
  catalog(path: string, deps: number[], fn: Callback, check: CatalogCheck | undefined, arity: number, nested: number): number;
  variants(name: string, deps: number[], choices: Callback[]): number;
  transform(id: number, name: string, parameter: number, reflect: boolean, truncate: number, fast: boolean): number;
  boxFilter(id: number, radius: number, reflect: boolean): number;
  iirGaussian(id: number, sigma: number, reflect: boolean): number;
  remap(id: number, map_y: NDArrayInput, map_x: NDArrayInput, order: number, reflect: boolean, cval: number): number;
  parabolicEnvelope(id: number, scale: number, lower: boolean): number;
  integral(id: number): number;
  binaryPointwise(id: number, other: NDArrayInput, op: string): number;
  compile(outputs: number[]): NativePlan;
}

interface Scope {
  handles: Set<Handle>;
  running: number;
  invoke<T>(fn: () => T): T;
}

class Resource<H extends Handle> {
  constructor(protected readonly scope: Scope, private readonly handle: H) { scope.handles.add(handle); }
  get isDisposed() { return !this.scope.handles.has(this.handle); }
  protected get native() {
    if (this.isDisposed) throw new Error('Pipeline or plan has been disposed');
    return this.handle;
  }
  dispose() {
    if (this.scope.handles.delete(this.handle)) this.handle.delete();
  }
}

/** A reusable compiled plan, independent of the lifetime of its builder. */
export class PipelinePlan<T> extends Resource<NativePlan> {
  #running = false;
  readonly #webgpuMeta: CompiledWebGpuMeta;

  constructor(
    scope: Scope,
    handle: NativePlan,
    webgpuMeta: CompiledWebGpuMeta = { inputCount: 0, chains: null },
  ) {
    super(scope, handle);
    this.#webgpuMeta = webgpuMeta;
  }

  private execute<R>(fn: (plan: NativePlan) => R): R {
    if (this.#running) throw new Error('Pipeline plan is already running');
    const plan = this.native;
    this.#running = true;
    ++this.scope.running;
    try {
      return this.scope.invoke(() => fn(plan));
    } finally {
      --this.scope.running;
      this.#running = false;
    }
  }
  run(...inputs: unknown[]): T {
    const result = this.execute(plan => plan.run(inputs));
    if (!Array.isArray(result)) throw result.error;
    return (result.length === 1 ? result[0] : result) as T;
  }
  /** Execute the compiled plan on WebGPU when eligible (or fall back to CPU in `'auto'` mode). */
  async runAsync(
    inputs: unknown[] | unknown = [],
    options: PipelineRunAsyncOptions = {},
  ): Promise<T> {
    const backend = options.backend ?? 'auto';
    if (backend !== 'auto' && backend !== 'cpu' && backend !== 'webgpu') {
      throw new RangeError('Pipeline runAsync backend must be auto, cpu, or webgpu');
    }
    if (this.isDisposed) {
      throw new Error('Pipeline or plan has been disposed');
    }
    const args = normalizeAsyncInputs(inputs, this.#webgpuMeta.inputCount);
    if (backend === 'cpu') {
      return this.run(...args);
    }
    if (this.#running) {
      throw new Error('Pipeline plan is already running');
    }

    const { chains } = this.#webgpuMeta;
    let failureReason = 'Pipeline graph is not a single-input linear/pure WebGPU stage chain';

    if (chains !== null && args.length === 1) {
      let inputNd: NDArray | null = null;
      try {
        const raw = args[0];
        if (raw instanceof NDArray) {
          if (isContiguousNDArray(raw)) inputNd = raw;
        } else if (
          raw instanceof HeapNDArray ||
          (ArrayBuffer.isView(raw) && !(raw instanceof DataView)) ||
          Array.isArray(raw)
        ) {
          inputNd = asNDArray(raw as NDArrayInput);
        }
      } catch {
        inputNd = null;
      }

      if (inputNd !== null) {
        this.#running = true;
        ++this.scope.running;
        try {
          const resolvedChains = resolveWebGpuChains(chains);
          if (resolvedChains !== null) {
            const execOpts = { allowFloat64Downcast: options.allowFloat64Downcast };
            const results: NDArray[] = [];
            let allSucceeded = true;
            for (const stages of resolvedChains) {
              const out = await runPipelineWebGpu(stages, inputNd, options.device, execOpts);
              if (out === null) {
                allSucceeded = false;
                break;
              }
              results.push(out);
            }
            if (allSucceeded) {
              return (results.length === 1 ? results[0] : results) as T;
            }
            failureReason = 'WebGPU backend is unavailable or does not support one or more pipeline stages/dtypes';
          } else {
            failureReason = 'WebGPU backend could not resolve remap/binaryPointwise operands';
          }
        } finally {
          --this.scope.running;
          this.#running = false;
        }
      } else {
        failureReason = 'WebGPU backend requires a contiguous array input';
      }
    }

    if (backend === 'webgpu') {
      throw new WebGpuUnsupportedError(failureReason);
    }
    return this.run(...args);
  }
  /** Write one pure image chain directly to a live same-SDK heap allocation. */
  runInto(out: HeapNDArray, ...inputs: NDArrayInput[]): HeapNDArray {
    const failure = this.execute(plan => plan.runInto(out, inputs));
    if (failure) throw failure.error;
    return out;
  }
  explain(): string { return this.scope.invoke(() => this.native.explain()); }
  override dispose() {
    if (this.#running) throw new Error('Cannot dispose a running pipeline plan');
    super.dispose();
  }
}

/** Explicit image transforms preserve 1–4 spatial axes. Only rgb2gray consumes a trailing RGB axis. */
export class Pipeline extends Resource<NativePipeline> {
  readonly #owner = Symbol();
  readonly #names: WeakMap<Callable, string>;
  readonly #nodes = new Map<number, RecordedNode>();
  #inputCount = 0;
  #hasSideEffects = false;

  constructor(scope: Scope, native: NativePipeline, names: WeakMap<Callable, string>) {
    super(scope, native);
    this.#names = names;
  }

  input(): DynamicInput;
  input<T>(): PipelineNode<T>;
  input<T>(): PipelineNode<T> {
    const id = this.scope.invoke(() => this.native.input());
    this.#nodes.set(id, { kind: 'input' });
    ++this.#inputCount;
    return new Reference<T>(this.#owner, id);
  }

  constant<T extends Literal>(value: T): PipelineNode<T> {
    if ((typeof value === 'object' && value !== null) || typeof value === 'function') {
      throw new TypeError('Pipeline constants must be immutable primitives');
    }
    const id = this.scope.invoke(() => this.native.constant(value));
    this.#nodes.set(id, { kind: 'nonWebGpu' });
    return new Reference<T>(this.#owner, id);
  }

  private captureCall<F extends Callable>(fn: F, args: unknown[], pure: boolean) {
    if (typeof fn !== 'function') throw new TypeError('Pipeline callback must be a function');
    const { ids, resolve, nested } = capture(this.#owner, args);
    const invoke = guarded((values: unknown[]) => Reflect.apply(fn, undefined, resolve(values)));
    const path = pure ? undefined : this.#names.get(fn);
    const check = path ? guarded((values: unknown[], fields: Float64Array, shapes: number, options?: CatalogOptions) =>
      catalogKey(resolve(values), fields, shapes, options)) : undefined;
    const outId = this.scope.invoke(() => path
      ? this.native.catalog(path, ids, invoke, check, args.length, nested)
      : this.native.call(pure && fn.name || 'callback', ids, invoke, pure));
    if (!pure) this.#hasSideEffects = true;
    this.#nodes.set(outId, { kind: 'nonWebGpu' });
    return new Reference<ReturnType<F>>(this.#owner, outId);
  }

  /** Ordered, even when unused. Eligible SDK calls tune their own worker budget. */
  call<F extends Callable>(fn: F, ...args: ArgumentsOf<Parameters<F>>): PipelineNode<ReturnType<F>> {
    return this.captureCall(fn, args, false);
  }

  /** Declare an operation pure: no effects, mutation, or observable identity. */
  pure<F extends Callable>(fn: F, ...args: ArgumentsOf<Parameters<F>>): PipelineNode<ReturnType<F>> {
    return this.captureCall(fn, args, true);
  }

  /** Equivalent pure implementations. Each live execution calls exactly one. */
  variants<F extends Callable>(functions: readonly F[], ...args: ArgumentsOf<Parameters<F>>): PipelineNode<ReturnType<F>> {
    if (!Array.isArray(functions) || functions.length < 2) {
      throw new TypeError('Pipeline variants require at least two functions');
    }
    const { ids, resolve } = capture(this.#owner, args);
    const choices = Array.from(functions, fn => {
      if (typeof fn !== 'function') throw new TypeError('Each pipeline variant must be a function');
      return guarded((values: unknown[]) => Reflect.apply(fn, undefined, resolve(values)));
    });
    const outId = this.scope.invoke(() =>
      this.native.variants(functions[0].name || 'variants', ids, choices));
    this.#nodes.set(outId, { kind: 'nonWebGpu' });
    return new Reference<ReturnType<F>>(this.#owner, outId);
  }

  private transform(x: ImageNode, name: string, parameter: number, mode: Mode = 'nearest', truncate = 4,
                    fast = false): PipelineNode<NDArray> {
    if (typeof parameter !== 'number' || typeof truncate !== 'number') {
      throw new TypeError('Pipeline transform parameters must be numbers');
    }
    if (mode !== 'nearest' && mode !== 'reflect') throw new RangeError('Pipeline gaussian mode must be nearest or reflect');
    const id = nodeIndex(this.#owner, x);
    const outId = this.scope.invoke(() =>
      this.native.transform(id, name, parameter, mode === 'reflect', truncate, fast));
    const webgpuOp = buildTransformWebGpuOp(name, parameter, mode, truncate, fast);
    this.#nodes.set(outId, webgpuOp ? { kind: 'stage', parentId: id, op: webgpuOp } : { kind: 'nonWebGpu' });
    return new Reference<NDArray>(this.#owner, outId);
  }
  rgb2gray(x: ImageNode) { return this.transform(x, 'rgb2gray', 0); }
  /** Fast precision uses float32 arithmetic and requires a 2D float32 input at this node. */
  gaussian(x: ImageNode, sigma = 1, mode: Mode = 'nearest', truncate = 4, precision: GaussianPrecision = 'precise') {
    if (precision !== 'precise' && precision !== 'fast') {
      throw new RangeError('Pipeline gaussian precision must be precise or fast');
    }
    return this.transform(x, 'gaussian', sigma, mode, truncate, precision === 'fast');
  }
  sobel(x: ImageNode) { return this.transform(x, 'sobel', 0); }
  prewitt(x: ImageNode) { return this.transform(x, 'prewitt', 0); }
  scharr(x: ImageNode) { return this.transform(x, 'scharr', 0); }
  float32(x: ImageNode) { return this.transform(x, 'float32', 0); }
  float64(x: ImageNode) { return this.transform(x, 'float64', 0); }
  scale(x: ImageNode, value: number) { return this.transform(x, 'scale', value); }
  add(x: ImageNode, value: number) { return this.transform(x, 'add', value); }
  clamp(x: ImageNode) { return this.transform(x, 'clamp', 0); }
  greater(x: ImageNode, threshold: number) { return this.transform(x, 'greater', threshold); }
  invert(x: ImageNode) { return this.transform(x, 'invert', 0); }

  boxFilter(x: ImageNode, radius = 1, mode: Mode = 'nearest'): PipelineNode<NDArray> {
    if (typeof radius !== 'number') throw new TypeError('Pipeline boxFilter radius must be a number');
    if (mode !== 'nearest' && mode !== 'reflect') throw new RangeError('Pipeline boxFilter mode must be nearest or reflect');
    const id = nodeIndex(this.#owner, x);
    const outId = this.scope.invoke(() =>
      this.native.boxFilter(id, radius, mode === 'reflect'));
    this.#nodes.set(outId, { kind: 'stage', parentId: id, op: { op: 'boxFilter', radius, mode } });
    return new Reference<NDArray>(this.#owner, outId);
  }

  iirGaussian(x: ImageNode, sigma = 1, mode: Mode = 'nearest'): PipelineNode<NDArray> {
    if (typeof sigma !== 'number') throw new TypeError('Pipeline iirGaussian sigma must be a number');
    if (mode !== 'nearest' && mode !== 'reflect') throw new RangeError('Pipeline iirGaussian mode must be nearest or reflect');
    const id = nodeIndex(this.#owner, x);
    const outId = this.scope.invoke(() =>
      this.native.iirGaussian(id, sigma, mode === 'reflect'));
    this.#nodes.set(outId, { kind: 'stage', parentId: id, op: { op: 'iirGaussian', sigma, mode } });
    return new Reference<NDArray>(this.#owner, outId);
  }

  remap(
    x: ImageNode,
    map_y: NDArrayInput,
    map_x: NDArrayInput,
    order = 1,
    mode: Mode = 'nearest',
    cval = 0,
  ): PipelineNode<NDArray> {
    if (typeof order !== 'number' || typeof cval !== 'number') {
      throw new TypeError('Pipeline remap order and cval must be numbers');
    }
    if (mode !== 'nearest' && mode !== 'reflect') throw new RangeError('Pipeline remap mode must be nearest or reflect');
    const id = nodeIndex(this.#owner, x);
    const outId = this.scope.invoke(() =>
      this.native.remap(id, map_y, map_x, order | 0, mode === 'reflect', cval));
    this.#nodes.set(outId, { kind: 'remap', parentId: id, mapY: map_y, mapX: map_x, order: order | 0, mode, cval });
    return new Reference<NDArray>(this.#owner, outId);
  }

  parabolicEnvelope(x: ImageNode, scale = 1, lower = true): PipelineNode<NDArray> {
    if (typeof scale !== 'number') throw new TypeError('Pipeline parabolicEnvelope scale must be a number');
    const id = nodeIndex(this.#owner, x);
    const outId = this.scope.invoke(() =>
      this.native.parabolicEnvelope(id, scale, Boolean(lower)));
    this.#nodes.set(outId, { kind: 'stage', parentId: id, op: { op: 'parabolicEnvelope', scale, lower: Boolean(lower) } });
    return new Reference<NDArray>(this.#owner, outId);
  }

  integral(x: ImageNode): PipelineNode<NDArray> {
    const id = nodeIndex(this.#owner, x);
    const outId = this.scope.invoke(() =>
      this.native.integral(id));
    this.#nodes.set(outId, { kind: 'stage', parentId: id, op: { op: 'integral' } });
    return new Reference<NDArray>(this.#owner, outId);
  }

  binaryPointwise(x: ImageNode, other: NDArrayInput, op: PipelineBinaryOp = 'sub'): PipelineNode<NDArray> {
    if (op !== 'sub' && op !== 'mul' && op !== 'div' && op !== 'min' && op !== 'max') {
      throw new RangeError('Pipeline binaryPointwise op must be sub, mul, div, min or max');
    }
    const id = nodeIndex(this.#owner, x);
    const outId = this.scope.invoke(() =>
      this.native.binaryPointwise(id, other, op));
    this.#nodes.set(outId, { kind: 'binaryPointwise', parentId: id, other, binaryOp: op });
    return new Reference<NDArray>(this.#owner, outId);
  }

  private extractWebGpuChains(outputIds: readonly number[]): RecordedStageNode[][] | null {
    if (this.#hasSideEffects || this.#inputCount !== 1) return null;
    const chains: RecordedStageNode[][] = [];
    for (const outId of outputIds) {
      const chain: RecordedStageNode[] = [];
      const visited = new Set<number>();
      let cur = outId;
      while (true) {
        if (visited.has(cur)) return null;
        visited.add(cur);
        const node = this.#nodes.get(cur);
        if (!node || node.kind === 'nonWebGpu') return null;
        if (node.kind === 'input') break;
        chain.push(node);
        cur = node.parentId;
      }
      if (chain.length === 0) return null;
      chain.reverse();
      chains.push(chain);
    }
    return chains;
  }

  compile<N extends [PipelineNode, ...PipelineNode[]]>(...outputs: N): PipelinePlan<Outputs<N>> {
    if (!outputs.length) throw new TypeError('Pipeline requires at least one output');
    const ids = outputs.map(node => nodeIndex(this.#owner, node));
    const webgpuMeta: CompiledWebGpuMeta = {
      inputCount: this.#inputCount,
      chains: this.extractWebGpuChains(ids),
    };
    return new PipelinePlan<Outputs<N>>(
      this.scope,
      this.scope.invoke(() => this.native.compile(ids)),
      webgpuMeta,
    );
  }
}

export function createPipelineModule(mod: SlimCVWasmModule, modules: object) {
  const names = moduleNames(modules);
  const scope: Scope = { handles: new Set(), running: 0, invoke: createWasmCaller(mod) };
  const unpack = guarded(importImage.bind(null, mod));
  const pack = guarded(exportImage.bind(null, mod));
  const key = guarded(signature);
  return {
    create() {
      return new Pipeline(scope, scope.invoke(() => new mod.Pipeline(unpack, pack, key)), names);
    },
    dispose() {
      if (scope.running) throw new Error('Cannot destroy the SDK while a pipeline plan is running');
      for (const handle of scope.handles) handle.delete();
      scope.handles.clear();
    },
  };
}
