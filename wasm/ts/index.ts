import {
  HeapNDArray,
  NDArray,
  NDArrayInput,
  asNDArray,
  createWasmCaller,
  registerWasmTransposeHook,
  releaseScratchArena,
  translateWasmError,
  unregisterWasmTransposeHook,
} from './ndarray.js';
import type { AnyTypedArray, BorderMode, DTypeName, SlimCVWasmModule, WasmDType } from './types.js';
import { createColorModule } from './modules/color.js';
import { createDataModule } from './modules/data.js';
import { createDrawModule } from './modules/draw.js';
import { createExposureModule } from './modules/exposure.js';
import { createFeatureModule } from './modules/feature.js';
import { createFiltersModule } from './modules/filters.js';
import { createFutureModule } from './modules/future.js';
import { createGraphModule } from './modules/graph.js';
import { createIoModule } from './modules/io.js';
import { createMeasureModule } from './modules/measure.js';
import { createMetricsModule } from './modules/metrics.js';
import { createMorphologyModule } from './modules/morphology.js';
import { createRegistrationModule } from './modules/registration.js';
import { createRestorationModule } from './modules/restoration.js';
import { createSegmentationModule } from './modules/segmentation.js';
import { createTransformModule } from './modules/transform.js';
import { createUtilModule } from './modules/util.js';
import { createPipelineModule, type Pipeline } from './pipeline.js';

export { HeapNDArray, NDArray, asNDArray, translateWasmError };
export type { AnyTypedArray, BorderMode, DTypeName, NDArrayInput, SlimCVWasmModule, WasmDType };
export type { GaussianPrecision, Pipeline, PipelineNode, PipelinePlan } from './pipeline.js';

export interface InitSlimCVOptions {
  /** Number of worker threads to configure on startup (default: keep 1; set >1 up to 4 for parallel dispatch). */
  numThreads?: number;
  /** Custom locateFile handler passed to Emscripten createSlimCVModule. */
  locateFile?: (path: string, prefix: string) => string;
  /** Extra Emscripten module overrides. */
  moduleOptions?: Record<string, unknown>;
}

export interface SlimCVSDK {
  readonly version: string;
  readonly raw: SlimCVWasmModule;
  readonly NDArray: typeof NDArray;
  readonly HeapNDArray: typeof HeapNDArray;
  readonly asNDArray: typeof asNDArray;

  allocHeapArray(shape: number[], dtype?: DTypeName): HeapNDArray;
  toHeapArray(input: NDArrayInput, shape?: number[], dtype?: DTypeName): HeapNDArray;
  pipeline(): Pipeline;
  hardwareReport(): string;
  tuningReport(): string;
  exportTuning(): string;
  importTuning(snapshot: string): void;

  readonly color: ReturnType<typeof createColorModule>;
  readonly data: ReturnType<typeof createDataModule>;
  readonly draw: ReturnType<typeof createDrawModule>;
  readonly exposure: ReturnType<typeof createExposureModule>;
  readonly feature: ReturnType<typeof createFeatureModule>;
  readonly filters: ReturnType<typeof createFiltersModule>;
  readonly future: ReturnType<typeof createFutureModule>;
  readonly graph: ReturnType<typeof createGraphModule>;
  readonly io: ReturnType<typeof createIoModule>;
  readonly measure: ReturnType<typeof createMeasureModule>;
  readonly metrics: ReturnType<typeof createMetricsModule>;
  readonly morphology: ReturnType<typeof createMorphologyModule>;
  readonly registration: ReturnType<typeof createRegistrationModule>;
  readonly restoration: ReturnType<typeof createRestorationModule>;
  readonly segmentation: ReturnType<typeof createSegmentationModule>;
  readonly transform: ReturnType<typeof createTransformModule>;
  readonly util: ReturnType<typeof createUtilModule>;

  setNumThreads(count: number): void;
  getNumThreads(): number;
  hasSimd128(): boolean;
  hasPthreads(): boolean;
  poolWorkersActive(): number;
  parallelDispatchCount(): number;
  destroy(): Promise<void>;
}

export function assertBrowserPthreadSupport(env: Record<string, unknown> = globalThis as Record<string, unknown>): void {
  const isBrowserContext = typeof env.window !== 'undefined' || typeof env.importScripts === 'function';
  if (!isBrowserContext) return;
  if (typeof env.SharedArrayBuffer === 'undefined' || env.crossOriginIsolated === false) {
    throw new Error(
      '@slimcv/wasm requires cross-origin isolation (Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp) for SharedArrayBuffer pthreads.',
    );
  }
}

export async function initSlimCV(options: InitSlimCVOptions = {}): Promise<SlimCVSDK> {
  assertBrowserPthreadSupport();
  const emModuleSpecifier = './slimcv.mjs';
  const imported = await import(/* webpackIgnore: true */ emModuleSpecifier);
  const createModule = imported.default as (opts?: Record<string, unknown>) => Promise<SlimCVWasmModule>;

  const modOpts: Record<string, unknown> = { ...(options.moduleOptions ?? {}) };
  if (options.locateFile) {
    modOpts.locateFile = options.locateFile;
  }

  const mod = await createModule(modOpts);
  if (options.numThreads !== undefined) {
    mod.setNumThreads(options.numThreads);
  }

  const modules = {
    color: createColorModule(mod),
    data: createDataModule(mod),
    draw: createDrawModule(mod),
    exposure: createExposureModule(mod),
    feature: createFeatureModule(mod),
    filters: createFiltersModule(mod),
    future: createFutureModule(mod),
    graph: createGraphModule(mod),
    io: createIoModule(mod),
    measure: createMeasureModule(mod),
    metrics: createMetricsModule(mod),
    morphology: createMorphologyModule(mod),
    registration: createRegistrationModule(mod),
    restoration: createRestorationModule(mod),
    segmentation: createSegmentationModule(mod),
    transform: createTransformModule(mod),
    util: createUtilModule(mod),
  };
  const pipelines = createPipelineModule(mod, modules);

  let destroyed = false;
  const invoke = createWasmCaller(mod);
  function active<T>(fn: () => T): T {
    if (destroyed) throw new Error('SlimCV SDK has been destroyed');
    return invoke(fn);
  }
  registerWasmTransposeHook(mod);

  return {
    version: '0.1.0',
    raw: mod,
    NDArray,
    HeapNDArray,
    asNDArray,
    allocHeapArray(shape: number[], dtype?: DTypeName) {
      return HeapNDArray.zeros(mod, shape, dtype);
    },
    toHeapArray(input: NDArrayInput, shape?: number[], dtype?: DTypeName) {
      return HeapNDArray.from(mod, input, shape, dtype);
    },
    pipeline: () => active(pipelines.create),
    hardwareReport: () => active(() => mod.hardwareReport()),
    tuningReport: () => active(() => mod.tuningReport()),
    exportTuning: () => active(() => mod.exportTuning()),
    importTuning(snapshot: string) {
      if (typeof snapshot !== 'string') throw new TypeError('Tuning snapshot must be a string');
      active(() => mod.importTuning(snapshot));
    },
    ...modules,

    setNumThreads(count: number) {
      mod.setNumThreads(count);
    },
    getNumThreads() {
      return mod.getNumThreads();
    },
    hasSimd128() {
      return mod.hasSimd128();
    },
    hasPthreads() {
      return mod.hasPthreads();
    },
    poolWorkersActive() {
      return mod.poolWorkersActive();
    },
    parallelDispatchCount() {
      return mod.parallelDispatchCount();
    },
    async destroy() {
      if (destroyed) return;
      pipelines.dispose();
      destroyed = true;
      unregisterWasmTransposeHook(mod);
      try {
        releaseScratchArena(mod);
      } catch {
        // ignore if module memory is no longer accessible
      }
      try {
        mod.shutdownThreadPool();
      } catch {
        // ignore if already shut down
      }
      if (mod.PThread && typeof mod.PThread.terminateAllThreads === 'function') {
        mod.PThread.terminateAllThreads();
      }
    },
  };
}
