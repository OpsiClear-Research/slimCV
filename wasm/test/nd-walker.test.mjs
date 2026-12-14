import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

function conductance(values, beta) {
  const mean = values.reduce((a, v) => a + v, 0) / values.length;
  const sigma = Math.sqrt(values.reduce((a, v) => a + (v - mean) ** 2, 0) / values.length);
  return (i, j, step) => Math.exp(-beta * ((values[i] - values[j]) / step) ** 2 / (10 * sigma)) + 1e-10;
}

function walk(data, markers, beta, spacing, full) {
  return sdk.segmentation.random_walker(data, markers, beta, 'cg_j', 1e-12, true, full, spacing);
}

test('1D hitting probabilities follow cumulative series resistance', () => {
  const data = Float64Array.of(0.2, 0.51, 0.3, 0.4, 0.45, 0.7, 0.91);
  const markers = Int16Array.of(76, 0, 0, 0, 0, 0, 5);
  const weight = conductance(data, 6);
  const resistance = [0];
  for (let i = 1; i < data.length; ++i) {
    resistance.push(resistance[i - 1] + 1 / weight(i - 1, i, 0.65));
  }
  const expected = resistance.map(r => r / resistance.at(-1));
  const probabilities = walk(data, markers, 6, [0.65], true);
  const labels = walk(data, markers, 6, [0.65], false);
  assert.deepEqual(probabilities.shape, [2, data.length]);
  assert.equal(probabilities.dtype, 'float64');
  assert.deepEqual(labels.shape, [data.length]);
  assert.deepEqual(labels.data, Int16Array.from(expected, p => p >= 0.5 ? 1 : 2));
  expected.forEach((p, i) => {
    assert.ok(Math.abs(probabilities.data[i] - p) < 1e-11);
    assert.ok(Math.abs(probabilities.data[i + data.length] - (1 - p)) < 1e-11);
  });
});

test('4D center has eight weighted neighbors and one output plane per sorted seed', () => {
  const shape = [3, 3, 3, 3];
  const center = 40;
  const bytes = Uint8Array.from({ length: 81 }, (_, i) => (i * 79 + 23) % 251);
  const weight = conductance(Float64Array.from(bytes, x => x / 255), 8);
  const spacing = [0.6, 1.5, 2.4, 0.9];
  const classes = [4, 12, 31, 61];
  const seeds = new Uint16Array(bytes.length).fill(61);
  seeds[center] = 0;
  const mass = classes.map(() => 0);
  [27, 9, 3, 1].forEach((stride, axis) => {
    const c = [2, 3, 0, 1][axis];
    for (const j of [center - stride, center + stride]) {
      seeds[j] = classes[c];
      mass[c] += weight(center, j, spacing[axis]);
    }
  });
  const total = mass.reduce((a, b) => a + b);
  const data = new NDArray(bytes, shape, 'uint8');
  const markers = new NDArray(seeds, shape, 'uint16');
  const probabilities = walk(data, markers, 8, spacing, true);
  const labels = walk(data, markers, 8, spacing, false);
  assert.deepEqual(probabilities.shape, [4, ...shape]);
  assert.deepEqual(labels.shape, shape);
  assert.equal(labels.dtype, 'uint16');
  seeds.forEach((seed, i) => {
    const winner = i === center ? mass.indexOf(Math.max(...mass)) : classes.indexOf(seed);
    assert.equal(labels.data[i], winner + 1);
    classes.forEach((value, c) => {
      const expected = i === center ? mass[c] / total : Number(value === seed);
      assert.ok(Math.abs(probabilities.data[c * bytes.length + i] - expected) < 1e-12);
    });
  });
});

test('singleton axes retain their positions, and equal votes select the first class', () => {
  const shape = [1, 1, 3, 1];
  const data = new NDArray(Float32Array.of(0, 1, 2), shape, 'float32');
  const markers = new NDArray(Uint8Array.of(9, 0, 3), shape, 'uint8');
  const labels = sdk.segmentation.random_walker(data, markers, 0);
  assert.deepEqual(labels.shape, shape);
  assert.deepEqual(labels.data, Uint8Array.of(2, 1, 1));
  assert.throws(() => walk(data, markers, 0, [1, 1, 1], false), /spacing/i);
  assert.throws(() => walk(data, markers.reshape(1, 3, 1, 1), 0, null, false), /shapes/i);
  assert.throws(() => sdk.segmentation.random_walker(
    data, markers, 0, 'cg_j', 0.001, true, false, null, { channel_axis: -1 },
  ), /channel_axis/i);
});
