import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

function allSites(image, radius, { spacing, p_norm, priority }) {
  const sites = new Map();
  image.data.forEach((label, index) => {
    if (!label) return;
    const point = [];
    for (let d = image.ndim - 1; d >= 0; --d) {
      point[d] = (index % image.shape[d]) * spacing[d];
      index = Math.floor(index / image.shape[d]);
    }
    if (!sites.has(label)) sites.set(label, []);
    sites.get(label).push(point);
  });
  const score = label => priority ? priority[label] : sites.get(label).length;
  const order = [...sites.keys()].sort((a, b) => score(b) - score(a) || b - a);
  const distance = (a, b) => {
    const delta = a.map((v, d) => Math.abs(v - b[d]));
    if (p_norm === Infinity) return Math.max(...delta);
    return p_norm === 2 ? Math.hypot(...delta) : delta.reduce((x, y) => x + y);
  };
  const kept = [];
  const result = image.data.slice();
  for (const label of order) {
    const points = sites.get(label);
    if (points.some(p => kept.some(q => distance(p, q) <= radius))) {
      result.forEach((v, i) => { if (v === label) result[i] = 0; });
    } else {
      kept.push(...points);
    }
  }
  return result;
}

test('all spatial axes participate in weighted nearest-label decisions', () => {
  const scores = Int32Array.from({ length: 32 }, (_, i) => i % 5 - 2);
  for (const shape of [[53], [9, 12], [5, 6, 7], [5, 4, 4, 5]]) {
    const size = shape.reduce((a, b) => a * b);
    const values = Int16Array.from({ length: size }, (_, i) =>
      i % 5 === 1 ? 0 : (17 * i + Math.floor(i / 9) + 3) % 31 + 1);
    const image = new NDArray(values, shape, 'int16');
    const before = values.slice();
    const spacing = [1.5, 0.5, 1.25, 0.75].slice(-shape.length);
    for (const p_norm of [1, 2, Infinity]) {
      for (const priority of [null, scores]) {
        const options = { spacing, p_norm, priority };
        const expected = allSites(image, 1.125, options);
        const actual = sdk.morphology.remove_objects_by_distance(image, 1.125, options);
        assert.deepEqual(actual.shape, shape);
        assert.equal(actual.dtype, image.dtype);
        assert.deepEqual(actual.data, expected);
        assert.deepEqual(image.data, before);
      }
    }
  }
});

test('opposite 4D corners meet the weighted cutoff exactly, including in-place output', () => {
  const remove = sdk.morphology.remove_objects_by_distance;
  const priority = Float64Array.of(0, 3, -1);
  const spacing = [1, 1, 2, 1]; // Weighted displacement (1, 2, 2, 4).
  for (const [p, cutoff] of [[1, 9], [2, 5], [Infinity, 4]]) {
    const image = NDArray.zeros([2, 3, 2, 5], 'uint64');
    image.data[0] = 1n;
    image.data[image.size - 1] = 2n;
    const below = remove(image, cutoff * (1 - Number.EPSILON), priority, p, spacing);
    assert.deepEqual(below.data, image.data);
    const expected = image.data.slice();
    expected[image.size - 1] = 0n;
    assert.equal(remove(image, cutoff, priority, p, spacing, image), image);
    assert.deepEqual(image.data, expected);
  }
});

test('default object size includes interiors; ties favor higher IDs across planes', () => {
  const remove = sdk.morphology.remove_objects_by_distance;
  const image = NDArray.zeros([7, 3, 3, 3], 'uint16');
  image.data.fill(3, 0, 81);
  image.data.fill(8, 81, 108);
  image.data.fill(8, 135, 162);
  image.data.fill(4, 162);
  const options = { spacing: [0.5, 1, 2, 1.25], p_norm: Infinity };
  const out = NDArray.zeros(image.shape, 'int32');
  assert.equal(remove(image, 0.5, { ...options, out }), out);
  assert.deepEqual(out.data, Int32Array.from(image.data, x => x === 8 ? 0 : x));
  const tied = remove(image, 0.5, { ...options, priority: new Float64Array(9) });
  assert.deepEqual(tied.data, image.data.map(x => x === 8 ? 8 : 0));
});

test('64-bit priority differences survive double rounding and true ties use the larger ID', () => {
  const remove = sdk.morphology.remove_objects_by_distance;
  const image = new NDArray(Int32Array.of(1, 2), [2, 1, 1, 1], 'int32');
  for (const priority of [BigInt64Array.of(0n, -(2n ** 62n) + 1n, -(2n ** 62n)),
                          BigUint64Array.of(0n, 2n ** 63n + 1n, 2n ** 63n)]) {
    assert.deepEqual(remove(image, 1, { priority }).data, Int32Array.of(1, 0));
    priority[1] = priority[2];
    assert.deepEqual(remove(image, 1, { priority }).data, Int32Array.of(0, 2));
  }
});

test('large weighted coordinates do not wrap when squared', () => {
  const image = NDArray.zeros([32768, 1, 1, 1], 'uint8');
  image.data[0] = 1;
  image.data[32767] = 2;
  const options = { spacing: [16, 1, 1, 1] };
  const remove = sdk.morphology.remove_objects_by_distance;
  assert.deepEqual(remove(image, 32767 * 16 - 1, options).data, image.data);
  const expected = image.data.slice();
  expected[0] = 0;
  assert.deepEqual(remove(image, 32767 * 16, options).data, expected);
});

test('invalid ranks, labels, distances, spacing and priorities cannot overwrite out', () => {
  const remove = sdk.morphology.remove_objects_by_distance;
  for (const shape of [[], [1, 1, 1, 1, 1]]) {
    assert.throws(() => remove(NDArray.zeros(shape, 'int16'), 1), /1D to 4D/);
  }
  for (const shape of [[1, 1, 0, 1], [1, 1, 1, 32769]]) {
    assert.throws(() => remove(NDArray.zeros(shape, 'uint8'), 1), /shape/i);
  }
  const shape = [1, 1, 1, 2];
  const image = new NDArray(Int32Array.of(1, 2), shape, 'int32');
  const out = new NDArray(Int32Array.of(11, 12), shape, 'int32');
  for (const spacing of [[1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1.3]]) {
    assert.throws(() => remove(image, 1, { spacing, out }), /spacing/i);
  }
  for (const priority of [[], [0, 1], [[0, 1, 2]], [0, NaN, 2]]) {
    assert.throws(() => remove(image, 1, { priority, out }), /priorit/i);
  }
  for (const radius of [-1, Infinity, NaN, 1048577]) {
    assert.throws(() => remove(image, radius, { out }), /distance/i);
  }
  assert.throws(() => remove(image, 1, { p_norm: 3, out }), /p_norm/);
  assert.throws(() => remove(new NDArray(Int32Array.of(-1, 2), shape, 'int32'), 1, { out }), /labels/);
  const wide = new NDArray(BigUint64Array.of(1n, 2n ** 48n + 2n), shape, 'uint64');
  assert.throws(() => remove(wide, 1, { out }), /labels/);
  assert.deepEqual(out.data, Int32Array.of(11, 12));
});
