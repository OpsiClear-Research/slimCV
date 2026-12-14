import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

const product = shape => shape.reduce((a, b) => a * b, 1);
function coordinates(index, shape) {
  const coords = new Array(shape.length);
  for (let d = shape.length - 1; d >= 0; --d) {
    coords[d] = index % shape[d];
    index = Math.floor(index / shape[d]);
  }
  return coords;
}

const mean = values => values.reduce((sum, x) => sum + x, 0) / values.length;

// Direct, two-pass centered NCC. Sample every axis independently, including
// the last one: a trailing extent of three or four is not a channel axis.
function reference(image, template, pad, mode, constant) {
  const shape = image.shape.map((n, d) => pad ? n : n - template.shape[d] + 1);
  const origin = template.shape.map(k => pad ? Math.floor(k / 2) : 0);
  const offsets = Array.from({ length: template.size }, (_, i) => coordinates(i, template.shape));
  const templateMean = mean(template.data);
  const weights = Float64Array.from(template.data, x => x - templateMean);
  const ssd = weights.reduce((sum, x) => sum + x * x, 0);
  const samples = new Float64Array(template.size);
  const eps = image.dtype === 'float32' ? 2 ** -23 : Number.EPSILON;
  const data = Float64Array.from({ length: product(shape) }, (_, i) => {
    const p = coordinates(i, shape);
    for (let j = 0; j < offsets.length; ++j) {
      let flat = 0;
      for (let d = 0; d < shape.length; ++d) {
        const n = image.shape[d];
        let x = p[d] + offsets[j][d] - origin[d];
        if (x < 0 || x >= n) {
          if (mode === 'constant') { flat = -1; break; }
          if (mode === 'wrap') x = (x + n) % n;
          else if (mode === 'edge') x = x < 0 ? 0 : n - 1;
          else if (mode === 'reflect') x = x < 0 ? -x : 2 * n - 2 - x;
          else if (mode === 'symmetric') x = x < 0 ? -x - 1 : 2 * n - 1 - x;
        }
        flat = flat * n + x;
      }
      samples[j] = flat < 0 ? constant : image.data[flat];
    }
    const mu = mean(samples);
    let numerator = 0, variance = 0;
    for (let j = 0; j < samples.length; ++j) {
      const delta = samples[j] - mu;
      numerator += weights[j] * delta;
      variance += delta * delta;
    }
    const denominator = Math.sqrt(variance * ssd);
    return denominator > eps ? numerator / denominator : 0;
  });
  return { shape, data };
}

function assertClose(actual, expected, tol = 2e-12) {
  assert.deepEqual(actual.shape, expected.shape);
  for (let i = 0; i < actual.data.length; ++i) {
    assert.ok(Math.abs(actual.data[i] - expected.data[i]) <= tol,
      `index ${i}: ${actual.data[i]} != ${expected.data[i]}`);
  }
}

for (const [shape, size, start] of [
  [[17], [4], [7]],
  [[3, 5, 7], [2, 2, 3], [1, 2, 0]],
  [[3, 4, 5, 4], [2, 3, 2, 4], [1, 0, 2, 0]],
]) {
  test(`match_template ${shape.length}D: valid and even centered padding`, () => {
    const image = new NDArray(Float64Array.from({ length: product(shape) },
      (_, i) => Math.sin(i * i + 0.3 * i)), shape, 'float64');
    const template = new NDArray(Float64Array.from({ length: product(size) }, (_, i) => {
      const index = coordinates(i, size).reduce((p, x, d) => p * shape[d] + x + start[d], 0);
      return image.data[index];
    }), size, 'float64');
    for (const mode of [null, 'constant', 'edge', 'reflect', 'symmetric', 'wrap']) {
      const pad = mode !== null;
      const actual = sdk.feature.match_template(image, template, pad, mode ?? 'constant', -2.75);
      assert.equal(actual.dtype, 'float64');
      assertClose(actual, reference(image, template, pad, mode, -2.75));
      const peak = start.map((x, d) => pad ? x + Math.floor(size[d] / 2) : x);
      assert.deepEqual(coordinates(actual.data.indexOf(Math.max(...actual.data)), actual.shape), peak);
    }
  });
}

test('match_template statistical and ramp padding account for the full template width', () => {
  const image = Float64Array.of(4, 1, 9, 2, 8);
  const template = Float64Array.of(0, 2, -1, 3);
  for (const [mode, left, right] of [
    ['minimum', [1, 1], 1], ['maximum', [9, 9], 9],
    ['mean', [4.8, 4.8], 4.8], ['median', [4, 4], 4], ['linear_ramp', [2, 3], 6],
  ]) {
    const padded = new NDArray(Float64Array.of(...left, ...image, right), [8], 'float64');
    const patch = new NDArray(template, [4], 'float64');
    assertClose(sdk.feature.match_template(image, template, true, mode), reference(padded, patch, false));
  }
});

for (const [shape, size, pad] of [
  [[513], [160], false], [[3, 3, 3, 80], [2, 2, 2, 48], true],
]) {
  test(`match_template ${shape.length}D: large float32 windows`, () => {
    const image = new NDArray(Float32Array.from({ length: product(shape) },
      (_, i) => Math.sin(i * i + 1)), shape, 'float32');
    const template = new NDArray(Float32Array.from({ length: product(size) },
      (_, i) => Math.cos(i * 19)), size, 'float32');
    const actual = sdk.feature.match_template(image, template, pad, 'reflect');
    assert.equal(actual.dtype, 'float32');
    assertClose(actual, reference(image, template, pad, 'reflect'), 2e-5);
  });
}

test('match_template flat, low-contrast, and high-offset windows', () => {
  const match = sdk.feature.match_template;
  for (const shape of [[8], [2, 2, 1, 2]]) {
    const data = Uint8Array.of(2, 0, 1, 4, 5, 7, 3, 6);
    const signal = new NDArray(data, shape, 'uint8');
    const flat = new NDArray(new Float64Array(8).fill(0.1), shape, 'float64');
    const offset = new NDArray(Float64Array.from(data, x => x + 2 ** 45), shape, 'float64');
    assert.deepEqual(match(signal, flat, true).data, new Float64Array(8));
    assert.deepEqual(match(flat, signal).data, Float64Array.of(0));
    assertClose(match(offset, signal), { shape: shape.map(() => 1), data: [1] });
  }
  const eps = 2 ** -23;
  const image = Float32Array.of(0, eps, eps, 1.5 * eps, 3.5 * eps);
  assert.deepEqual(match(image, Float32Array.of(-1, 1)).data, Float32Array.of(0, 0, 0, 1));
});

test('match_template rejects rank mismatches, empty or oversized extents, and invalid padding', () => {
  const match = sdk.feature.match_template;
  const zeros = shape => new NDArray(new Float64Array(product(shape)), shape, 'float64');
  for (const [image, template] of [
    [[], []], [[0], [0]], [[5], [0]], [[3], [4]],
    [[2, 3, 4, 5], [2, 4, 1, 2]], [[2, 3, 4, 5], [2, 3, 4]],
    [[1], [1, 1, 1, 1]], [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
  ]) {
    assert.throws(() => match(zeros(image), zeros(template), true), /rank|larger|empty/i);
  }
  assert.throws(() => match(zeros([3]), zeros([2]), true, 'unknown'), /padding mode/i);
});
