export type DTypeName =
  | 'bool'
  | 'uint8'
  | 'int8'
  | 'uint16'
  | 'int16'
  | 'uint32'
  | 'int32'
  | 'uint64'
  | 'int64'
  | 'float32'
  | 'float64'
  | 'complex64'
  | 'complex128';

export const enum WasmDType {
  Bool = 0,
  UInt8 = 1,
  Int8 = 2,
  UInt16 = 3,
  Int16 = 4,
  UInt32 = 5,
  Int32 = 6,
  UInt64 = 7,
  Int64 = 8,
  Float32 = 9,
  Float64 = 10,
  Complex64 = 11,
  Complex128 = 12,
}

export type AnyTypedArray =
  | Uint8Array
  | Int8Array
  | Uint16Array
  | Int16Array
  | Uint32Array
  | Int32Array
  | BigUint64Array
  | BigInt64Array
  | Float32Array
  | Float64Array;

export type BorderMode = 'reflect' | 'constant' | 'nearest' | 'mirror' | 'wrap' | 'edge';

export interface SlimCVWasmModule {
  _malloc(size: number): number;
  _free(ptr: number): void;
  _slimcv_wasm_shutdown_pool(): void;
  _slimcv_invert_raw?(inPtr: number, dt: number, n: number, signedFloat: number, outPtr: number): number;
  _slimcv_transpose_2d_raw?(inPtr: number, dt: number, rows: number, cols: number, outPtr: number): number;
  _slimcv_rgb2gray_2d_raw?(inPtr: number, dt: number, h: number, w: number, outPtr: number): number;
  _slimcv_sobel_2d_raw?(inPtr: number, dt: number, h: number, w: number, outPtr: number): number;
  _slimcv_gaussian_2d_raw?(
    inPtr: number,
    dt: number,
    h: number,
    w: number,
    sr: number,
    sc: number,
    modeCode: number,
    cval: number,
    truncate: number,
    preserveRange: number,
    outDt: number,
    outPtr: number,
  ): number;
  _slimcv_median_3x3_raw?(
    inPtr: number,
    dt: number,
    h: number,
    w: number,
    isCross: number,
    modeCode: number,
    cval: number,
    outPtr: number,
  ): number;
  _slimcv_adjust_gamma_f64_raw?(inPtr: number, n: number, gamma: number, gain: number, outPtr: number): number;
  _slimcv_label_bool_2d_raw?(
    inPtr: number,
    h: number,
    w: number,
    bgVal: number,
    conn: number,
    outPtr: number,
    outNumPtr: number,
  ): number;
  _slimcv_binary_erosion_2d_raw?(
    inPtr: number,
    h: number,
    w: number,
    fpPtr: number,
    fh: number,
    fw: number,
    modeCode: number,
    outPtr: number,
  ): number;
  HEAPU8: Uint8Array;
  HEAP8: Int8Array;
  HEAPU16: Uint16Array;
  HEAP16: Int16Array;
  HEAPU32: Uint32Array;
  HEAP32: Int32Array;
  HEAPU64?: BigUint64Array;
  HEAP64?: BigInt64Array;
  HEAPF32: Float32Array;
  HEAPF64: Float64Array;
  PThread?: { terminateAllThreads?: () => void };
  setNumThreads(count: number): void;
  getNumThreads(): number;
  hasSimd128(): boolean;
  hasPthreads(): boolean;
  shutdownThreadPool(): void;
  getExceptionMessage?(err: unknown): string | [string, string | undefined];
  VectorDouble: { new (): any };
  VectorInt: { new (): any };
  VectorString: { new (): any };
  [key: string]: any;
}
