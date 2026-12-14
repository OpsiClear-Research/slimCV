// Run in Node or import as a module from a cross-origin isolated browser page.
// Mirrors benchmarks/portable.cpp; both runtimes use the same high-resolution clock API.
import { initSlimCV } from '../dist/index.js';

const runtime = globalThis.process?.versions?.node
  ? { platform: process.platform, node: process.version }
  : { platform: 'browser', user_agent: navigator.userAgent };

const warmups = 17, samples = 101;

function fillInput(input) {
  let state = 81;
  for (let i = 0; i < input.length; ++i) {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    input[i] = (state >>> 16) / 65536;
  }
  input[0] = 0.375; // Exact tie: strict greater must return false.
}

// Direct 2-D convolution in double, independent of the SDK's separable passes.
const kernel = new Float64Array(81);
let total = 0;
for (let dy = -4; dy <= 4; ++dy) {
  for (let dx = -4; dx <= 4; ++dx) {
    const weight = Math.exp(-0.5 * (dy*dy + dx*dx));
    kernel[(dy + 4) * 9 + dx + 4] = weight;
    total += weight;
  }
}
for (let i = 0; i < kernel.length; ++i) kernel[i] /= total;

function gaussianReference(input, side, y, x) {
  let result = 0, i = 0;
  for (let dy = -4; dy <= 4; ++dy) {
    const row = Math.max(0, Math.min(side - 1, y + dy)) * side;
    for (let dx = -4; dx <= 4; ++dx) {
      result += kernel[i++] * input[row + Math.max(0, Math.min(side - 1, x + dx))];
    }
  }
  return result;
}

function validate(input, output, side, mask) {
  let sum = 0, maxError = 0;
  for (let i = 0; i < input.length; ++i) {
    // The inverted, clipped affine score exceeds 0.6875 exactly when x < 3/8.
    const expected = mask ? Number(input[i] < 0.375)
      : gaussianReference(input, side, Math.floor(i / side), i % side);
    const error = Math.abs(output[i] - expected);
    if (!(error <= (mask ? 0 : 1e-6))) {
      throw new Error(`${mask ? 'contrast_mask' : 'gaussian'} mismatch at ${i}: ${output[i]} vs ${expected}`);
    }
    maxError = Math.max(maxError, error);
    sum += output[i];
  }
  return { checksum_sum: sum, max_abs_error: maxError };
}

function measure(sdk, side, input, name, dtype, build) {
  const output = sdk.allocHeapArray([side, side], dtype);
  const p = sdk.pipeline();
  let plan;
  try {
    plan = p.compile(build(p, p.input()));
    const run = () => plan.runInto(output, input);
    const us = new Float64Array(samples);
    for (let i = 0; i < warmups; ++i) run();
    for (let i = 0; i < samples; ++i) {
      const start = performance.now();
      run();
      us[i] = (performance.now() - start) * 1000;
    }
    us.sort();
    const report = plan.explain();
    const dispatch = report.match(/ workers=1 simd=(\S+) backend=cpu /);
    if (!dispatch) throw new Error(`expected one CPU worker: ${report}`);
    console.log(JSON.stringify({
      sdk: 'wasm', ...runtime, case: name, side,
      backend: 'cpu', simd: dispatch[1], simd128_available: sdk.hasSimd128(), workers: 1,
      warmups, samples, median_us: us[Math.floor(samples / 2)], p95_us: us[Math.ceil(0.95 * samples) - 1],
      ...validate(input.data, output.data, side, dtype === 'bool'),
    }));
  } finally {
    plan?.dispose();
    p.dispose();
    output.dispose();
  }
}

const sdk = await initSlimCV({ numThreads: 1 });
try {
  for (const side of [256, 512]) {
    const input = sdk.allocHeapArray([side, side], 'float32');
    try {
      fillInput(input.data);
      measure(sdk, side, input, 'contrast_mask', 'bool', (p, x) =>
        p.greater(p.invert(p.clamp(p.add(p.scale(x, 1.5), -0.25))), 0.6875));
      measure(sdk, side, input, 'gaussian', 'float32', (p, x) => p.gaussian(x, 1, 'nearest', 4));
    } finally {
      input.dispose();
    }
  }
} finally {
  await sdk.destroy();
}
