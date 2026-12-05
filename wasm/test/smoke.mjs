import assert from 'node:assert/strict';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const buildDir = process.argv[2];
if (!buildDir) {
  throw new Error('Usage: node smoke.mjs <build_dir>');
}
const modFactory = (await import(pathToFileURL(path.join(buildDir, 'slimcv.mjs')).href)).default;
const mod = await modFactory();

console.log('hasSimd128:', mod.hasSimd128(), 'hasPthreads:', mod.hasPthreads(), 'threads:', mod.getNumThreads());
assert.equal(mod.hasSimd128(), true, 'Expected SIMD128 enabled');
assert.equal(mod.hasPthreads(), true, 'Expected pthreads enabled');

// Test rgb2gray on uint8 RGB (600x600 > parallel_min to trigger pthread pool!)
const H = 600, W = 600;
const rgb = new Uint8Array(H * W * 3);
for (let i = 0; i < H * W; ++i) {
  rgb[3 * i] = (i * 17) & 255;
  rgb[3 * i + 1] = (i * 53) & 255;
  rgb[3 * i + 2] = (i * 97) & 255;
}

function readAndFree(wasmArr) {
  try {
    const ptr = wasmArr.dataPtr();
    const bytes = wasmArr.byteLength();
    const f64 = new Float64Array(wasmArr.numel());
    new Uint8Array(f64.buffer).set(mod.HEAPU8.subarray(ptr, ptr + bytes));
    return f64;
  } finally {
    wasmArr.delete();
  }
}

function runGray(threads) {
  mod.setNumThreads(threads);
  const p = mod._malloc(rgb.byteLength);
  const sh = new mod.VectorDouble();
  sh.push_back(H); sh.push_back(W); sh.push_back(3);
  try {
    mod.HEAPU8.set(rgb, p);
    return readAndFree(mod.smokeRgb2Gray(p, 1, sh));
  } finally {
    sh.delete();
    mod._free(p);
  }
}

const g1 = runGray(1);
const g4 = runGray(4);
assert.equal(mod.getNumThreads(), 4);
assert.equal(g1.length, H * W);
const expected0 = (rgb[0] / 255) * 0.2125 + (rgb[1] / 255) * 0.7154 + (rgb[2] / 255) * 0.0721;
assert.ok(Math.abs(g1[0] - expected0) < 1e-12, `g1[0]=${g1[0]} expected=${expected0}`);
let maxDiff = 0;
for (let i = 0; i < g1.length; ++i) {
  const d = Math.abs(g1[i] - g4[i]);
  if (d > maxDiff) maxDiff = d;
}
assert.equal(maxDiff, 0, `1t vs 4t rgb2gray diff=${maxDiff}`);

// Test gaussian & sobel + C++ exception propagation
const p2 = mod._malloc(g1.byteLength);
const sh2 = new mod.VectorDouble();
sh2.push_back(H); sh2.push_back(W);
try {
  mod.HEAPU8.set(new Uint8Array(g1.buffer), p2);
  const blurred = readAndFree(mod.smokeGaussian2D(p2, 10, sh2, 1.5, 'reflect', 4.0, false));
  const edges = readAndFree(mod.smokeSobel2D(p2, 10, sh2));
  assert.equal(blurred.length, H * W);
  assert.equal(edges.length, H * W);
  assert.ok(edges.some((v) => v > 0), 'Expected non-zero sobel magnitude');
} finally {
  sh2.delete();
  mod._free(p2);
}

// Verify C++ exception reaches JS
let caught = false;
try {
  const badSh = new mod.VectorDouble();
  badSh.push_back(0); badSh.push_back(0);
  try {
    mod.smokeSobel2D(0, 10, badSh).delete();
  } finally {
    badSh.delete();
  }
} catch {
  caught = true;
}
assert.equal(caught, true, 'Expected C++ invalid_argument exception to propagate to JS');

// Clean shutdown of pthreads so Node exits immediately!
mod.shutdownThreadPool();
if (mod.PThread && typeof mod.PThread.terminateAllThreads === 'function') {
  mod.PThread.terminateAllThreads();
}
console.log('SMOKE_TEST_PASSED maxDiff_1t_4t=' + maxDiff);
