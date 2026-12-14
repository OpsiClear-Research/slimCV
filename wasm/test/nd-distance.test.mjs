import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

test('4D expansion prefers the smaller last coordinate, not the smaller flat index', () => {
  const labels = NDArray.zeros([2, 2, 2, 2], 'uint64');
  const high = (1n << 64n) - 1n;
  labels.data[1] = 5n;
  labels.data[8] = high;
  const result = sdk.segmentation.expand_labels(labels, 1, [1, 2, 3, 1]);
  assert.equal(result.dtype, 'uint64');
  assert.deepEqual(result.shape, labels.shape);
  const expected = labels.data.slice();
  expected[0] = expected[9] = high;
  assert.deepEqual(result.data, expected);
  assert.deepEqual(sdk.segmentation.expand_labels(labels, NaN).data, new BigUint64Array(16));
});

test('4D rounded radii include the Euclidean boundary for real and external sites', () => {
  const labels = NDArray.zeros([2, 2, 2, 2], 'int16');
  labels.data[0] = -4;
  const empty = NDArray.zeros(labels.shape, 'bool');
  const spacing = [0.5, 0.5, 0.5, 1.5];
  const radius = Math.sqrt(3);
  for (const [distance, inside] of [[radius, true], [radius - Number.EPSILON, false]]) {
    const expanded = sdk.segmentation.expand_labels(labels, distance, spacing);
    assert.equal(expanded.data[15], inside ? -4 : 0);
    const dilated = sdk.morphology.isotropic_dilation(empty, distance, null, spacing);
    assert.equal(dilated.data[7], Number(inside));
    const eroded = sdk.morphology.isotropic_erosion(NDArray.ones(labels.shape, 'bool'), distance, null, spacing);
    assert.equal(eroded.data[7], Number(!inside));
  }
  assert.deepEqual(sdk.segmentation.expand_labels(labels, 1, 0.5).data, new Int16Array(16).fill(-4));
});

// Exhaustive distances on a small grid avoid sharing the native line-sweep algorithm.
function binaryPass(mask, points, spacing, radius, erosion) {
  const sites = points.filter((_, i) => Boolean(mask[i]) !== erosion);
  if (!sites.length) sites.push([-1, 0, 0, 0]);
  return Uint8Array.from(points, p => {
    const near = sites.some(q => Math.sqrt(q.reduce((sum, x, axis) =>
      sum + ((x - p[axis]) * spacing[axis]) ** 2, 0)) <= radius);
    return Number(near !== erosion);
  });
}

test('all isotropic passes use all four axes with scalar or per-axis spacing and aliased out', () => {
  const shape = [3, 3, 3, 4];
  const points = Array.from({ length: 108 }, (_, i) =>
    [Math.floor(i / 36), Math.floor(i / 12) % 3, Math.floor(i / 4) % 3, i % 4]);
  const mask = Uint8Array.from(points, ([a, b, c, d]) =>
    (a < 2 && b < 2 && c < 2 && d < 3) || (a === 2 && b === 2 && d === 3) ? 9 : 0);
  for (const spacing of [0.75, [0.5, 1, 0.75, 0.5]]) {
    const factors = Array.isArray(spacing) ? spacing : Array(4).fill(spacing);
    for (const [name, passes] of [
      ['isotropic_erosion', [true]], ['isotropic_dilation', [false]],
      ['isotropic_opening', [true, false]], ['isotropic_closing', [false, true]],
    ]) {
      const expected = passes.reduce((input, erosion) => binaryPass(input, points, factors, 1, erosion), mask);
      const image = new NDArray(mask.slice(), shape, 'uint8');
      const result = sdk.morphology[name](image, 1, null, spacing);
      assert.equal(result.dtype, 'bool');
      assert.deepEqual(result.shape, shape);
      assert.deepEqual(result.data, expected);
      assert.equal(sdk.morphology[name](image, 1, image, spacing), image);
      assert.deepEqual(image.data, expected);
    }
  }
});

test('a resized fourth extent cannot read beyond the original typed array', () => {
  const image = NDArray.zeros([2, 2, 2, 2], 'uint8');
  image.shape[3] = 3;
  assert.throws(() => sdk.segmentation.expand_labels(image), /buffer/);
  assert.throws(() => sdk.morphology.isotropic_dilation(image, 1), /buffer/);
});

test('distance transforms reject out-of-domain rank and spacing without writing out', () => {
  for (const [shape, spacing, error] of [
    [[1, 1, 1, 1, 1], 1, /4D/],
    [[2, 2, 2, 2], [1, 1, 1], /spacing/],
    [[2, 2, 2, 2], [1, 1, 1, 0], /spacing/],
  ]) {
    const image = NDArray.zeros(shape, 'uint8');
    const out = NDArray.ones(shape, 'bool');
    assert.throws(() => sdk.segmentation.expand_labels(image, 0, spacing), error);
    assert.throws(() => sdk.morphology.isotropic_dilation(image, 0, out, spacing), error);
    assert.deepEqual(out.data, new Uint8Array(image.size).fill(1));
  }
});
