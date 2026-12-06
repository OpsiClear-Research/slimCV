import {
  HeapNDArray,
  NDArray,
  NDArrayInput,
  asNDArray,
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

export { HeapNDArray, NDArray, asNDArray, translateWasmError };
export type { AnyTypedArray, BorderMode, DTypeName, NDArrayInput, SlimCVWasmModule, WasmDType };

export interface InitSlimCVOptions {
  /** Base URL or path for bundled/downloaded datasets (passed to data module). */
  assetBaseUrl?: string;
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

  const color = createColorModule(mod);
  const data = createDataModule(mod, { assetBaseUrl: options.assetBaseUrl });
  const draw = createDrawModule(mod);
  const exposure = createExposureModule(mod);
  const feature = createFeatureModule(mod);
  const filters = createFiltersModule(mod);
  const future = createFutureModule(mod);
  const graph = createGraphModule(mod);
  const io = createIoModule(mod);
  const measure = createMeasureModule(mod);
  const metrics = createMetricsModule(mod);
  const morphology = createMorphologyModule(mod);
  const registration = createRegistrationModule(mod);
  const restoration = createRestorationModule(mod);
  const segmentation = createSegmentationModule(mod);
  const transform = createTransformModule(mod);
  const util = createUtilModule(mod);

  let destroyed = false;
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
    color,
    data,
    draw,
    exposure,
    feature,
    filters,
    future,
    graph,
    io,
    measure,
    metrics,
    morphology,
    registration,
    restoration,
    segmentation,
    transform,
    util,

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
