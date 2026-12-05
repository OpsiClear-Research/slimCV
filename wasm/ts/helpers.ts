import { NDArray } from './ndarray.js';

export function resolveChannelAxis(axis: number, ndim: number): number {
  const norm = axis < 0 ? ndim + axis : axis;
  if (norm < 0 || norm >= ndim) {
    throw new RangeError(`channel_axis ${axis} is out of bounds for array of dimension ${ndim}`);
  }
  return norm;
}

export function isOptionsObject(v: unknown): v is Record<string, any> {
  return (
    typeof v === 'object' &&
    v !== null &&
    !(v instanceof NDArray) &&
    !Array.isArray(v) &&
    !ArrayBuffer.isView(v)
  );
}

export function mulberry32Float(seed32: number): () => number {
  let state = seed32;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function createSeededRng(seed: number | (() => number) | null | undefined): () => number {
  if (typeof seed === 'function') return seed;
  if (seed === null || seed === undefined) return () => Math.random();
  const state = Math.floor(Number(seed)) >>> 0;
  return mulberry32Float(state === 0 ? 1 : state);
}

export function getNodeBuiltin<T = any>(name: string): T | null {
  const proc = (globalThis as any).process;
  if (proc && typeof proc.getBuiltinModule === 'function') {
    try {
      return proc.getBuiltinModule(name) as T;
    } catch {
      return null;
    }
  }
  return null;
}
