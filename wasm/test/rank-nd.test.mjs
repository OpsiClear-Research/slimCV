import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk, rank;
before(async () => {
  sdk = await initSlimCV({ numThreads: 2 });
  rank = sdk.filters.rank;
});
after(async () => { await sdk?.destroy(); });

function bytes(shape, value = i => (13 * i + Math.floor(i / 3) + 5) % 17) {
  return new NDArray(Uint8Array.from({ length: shape.reduce((a, b) => a * b) }, (_, i) => value(i)), shape, 'uint8');
}

// Brute force: visit each active footprint coordinate at every image position.
// Tests specify the anchor explicitly, independently of the public shift mapping.
function windows(image, fp, anchor, mask = null, excludeCenter = false) {
  const coords = (a, i) => a.shape.map((d, axis) => Math.floor(i / a.strides[axis]) % d);
  const offsets = [];
  fp.data.forEach((v, i) => {
    if (!(v > 0)) return;
    const delta = coords(fp, i).map((x, axis) => x - anchor[axis]);
    if (!excludeCenter || delta.some(x => x !== 0)) offsets.push(delta);
  });
  return Array.from(image.data, (_, i) => {
    const point = coords(image, i), samples = [];
    for (const offset of offsets) {
      let index = 0;
      for (let d = 0; d < point.length; ++d) {
        const x = point[d] + offset[d];
        if (x < 0 || x >= image.shape[d]) { index = -1; break; }
        index = index * image.shape[d] + x;
      }
      if (index >= 0 && (!mask || mask.data[index])) samples.push(image.data[index]);
    }
    return samples;
  });
}

const sum = values => values.reduce((s, v) => s + v, 0);
const mean = values => values.length ? sum(values) / values.length : 0;
const quantile = (values, p) => values.slice().sort((a, b) => a - b)[Math.floor(p * values.length)] ?? 0;

function checkHistogram(actual, shape, samples, depth, dtype) {
  assert.deepEqual(actual.shape, [...shape, depth]);
  assert.equal(actual.dtype, dtype);
  for (const [i, values] of samples.entries()) {
    for (let b = 0; b < depth; ++b) {
      const expected = values.length ? values.filter(v => v === b).length / values.length : 0;
      const observed = actual.data[i * depth + b];
      assert.ok(Math.abs(observed - expected) < (dtype === 'float32' ? 1e-7 : 1e-15),
        `pixel ${i}, bin ${b}: ${observed} != ${expected}`);
    }
  }
}

test('1D rank uses the sole axis, clipped masked windows and uint16 pixel values', () => {
  const image = new NDArray(Uint16Array.of(9, 740, 12, 0, 958, 18), [6], 'uint16');
  const fp = new NDArray(Float32Array.of(1, 2, -1, 1), [4], 'float32');
  const mask = new NDArray(Float32Array.of(0, 1, 1, 1, 0, 1), [6], 'float32');
  const samples = windows(image, fp, [3], mask);
  const out = NDArray.zeros([6], 'float32');
  assert.equal(rank.mean(image, fp, { out, mask, shift_x: 1 }), out);
  assert.deepEqual(out.data, Float32Array.from(samples, mean));
  const shifted = rank.generic.median(image, fp, { mask, shift_x: 1 });
  assert.deepEqual(shifted.data, Uint16Array.from(samples, v => quantile(v, 0.5)));
  const median = rank.median(image);
  assert.equal(median.dtype, 'uint16');
  assert.deepEqual(median.shape, [6]);
  assert.deepEqual(median.data, Uint16Array.of(740, 12, 12, 12, 18, 958));

  const low = new NDArray(Uint16Array.of(0, 1, 0, 0), [4], 'uint16');
  const box = NDArray.ones([3], 'bool');
  checkHistogram(rank.windowed_histogram(low, box), low.shape, windows(low, box, [1]), 2, 'float64');
});

test('3D percentile, bilateral and histogram kernels mix planes and shift the final axes', () => {
  const image = bytes([3, 2, 4]), fp = bytes([3, 3, 2], i => i % 3 !== 0);
  const mask = bytes(image.shape, i => i % 4 !== 1);
  const samples = windows(image, fp, [1, 2, 0], mask);
  const options = { shift_x: -1, shift_y: 1, mask };
  const percentile = rank.percentile(image, fp, { ...options, p0: 0.6 });
  assert.deepEqual(percentile.shape, image.shape);
  assert.deepEqual(percentile.data, Uint8Array.from(samples, v => quantile(v, 0.6)));
  const selected = rank.sum_percentile(image, fp, 'uint16', mask, -1, 1, 0.25, 0.75);
  assert.deepEqual(selected.data, Uint16Array.from(samples, values => sum(values.filter(v => {
    const cumulative = values.filter(x => x <= v).length;
    return cumulative >= 0.25 * values.length && cumulative <= 0.75 * values.length;
  }))));
  const bilateral = rank.bilateral.mean_bilateral(image, fp, { ...options, s0: 5, s1: 2 });
  assert.deepEqual(bilateral.data, Uint8Array.from(samples, (values, i) =>
    mean(values.filter(v => v > image.data[i] - 2 && v < image.data[i] + 5))));
  checkHistogram(rank.windowed_histogram(image, fp, 'float32', mask, -1, 1, 7),
    image.shape, samples, 7, 'float32');
});

test('4D shifted rank spans all axes, drops only the noise anchor and retains vector depth', () => {
  const image = bytes([3, 2, 3, 4]), fp = bytes([3, 2, 3, 2], i => i % 5 !== 0);
  const mask = bytes(image.shape, i => i % 5 !== 2);
  const anchor = [1, 0, 2, 0], options = { mask, shift_x: -1, shift_y: 1, shift_z: -1 };
  const samples = windows(image, fp, anchor, mask);
  const totals = rank.sum(image, fp, { ...options, out: 'uint16' });
  assert.deepEqual(totals.shape, image.shape);
  assert.deepEqual(totals.data, Uint16Array.from(samples, sum));
  const majority = rank.majority(image, fp, options);
  assert.deepEqual(majority.data, Uint8Array.from(samples, values => {
    const counts = new Array(17).fill(0);
    for (const v of values) ++counts[v];
    return counts.indexOf(Math.max(...counts));
  }));
  const neighbors = windows(image, fp, anchor, mask, true), before = fp.data.slice();
  const noise = rank.noise_filter(image, fp, options);
  assert.deepEqual(noise.data, Uint8Array.from(neighbors, (values, i) => {
    const c = image.data[i];
    return Math.min(c, 255 - c, ...values.map(v => Math.abs(c - v)));
  }));
  assert.deepEqual(fp.data, before);
  const out = NDArray.zeros([...image.shape, 5], 'float64');
  assert.equal(rank.generic.windowed_histogram(image, fp, { out, mask, shift_x: -1, shift_y: 1 }), out);
  checkHistogram(out, image.shape, windows(image, fp, [1, 0, 2, 1], mask), 5, 'float64');
});

test('compiled rank calls re-evaluate footprints for equal-volume reshapes', () => {
  const p = sdk.pipeline(), x = p.input(), f = p.input();
  const plan = p.compile(p.call(rank.generic.mean, x, f), p.call(rank.percentile, x, f, null, null, 0, 0, 0.5));
  p.dispose();
  try {
    for (const shape of [[24], [2, 3, 4], [2, 2, 3, 2], [2, 3, 2, 2]]) {
      const image = bytes(shape), fp = NDArray.ones(shape.map(() => 3), 'bool');
      const samples = windows(image, fp, shape.map(() => 1));
      const [averages, medians] = plan.run(image, fp);
      assert.deepEqual(averages, new NDArray(Uint8Array.from(samples, mean), shape, 'uint8'));
      assert.deepEqual(medians, new NDArray(Uint8Array.from(samples, v => quantile(v, 0.5)), shape, 'uint8'));
    }
  } finally { plan.dispose(); }
});

test('new rank forms reject invalid geometry and parameters before touching out', () => {
  const image = bytes([2, 3, 1, 2]), fp = NDArray.ones([3, 3, 3, 3], 'bool');
  const out = bytes(image.shape, () => 177), saved = out.data.slice();
  assert.throws(() => rank.mean(image, fp, out, bytes([3, 2, 1, 2])), /mask shape/i);
  assert.throws(() => rank.mean(image, fp, out.reshape(3, 2, 1, 2)), /output shape/i);
  assert.throws(() => rank.noise_filter(image, fp, { out, shift_x: 2 }), /shift/i);
  assert.throws(() => rank.median(image, fp, { out, shift_z: 2 ** 32 }), /shift/i);
  assert.throws(() => rank.percentile(image, fp, { out, p0: 1.2 }), /percentile/i);
  assert.throws(() => rank.sum_bilateral(image, fp, { out, s0: 2 ** 32 }), /radii/i);
  const hist = out.reshape(...image.shape, 1);
  assert.throws(() => rank.windowed_histogram(image, fp, { out: hist, n_bins: 3 }), /n_bins/);
  assert.throws(() => rank.windowed_histogram(image, fp, { n_bins: 257 }), /bins/i);
  assert.throws(() => rank.windowed_histogram(image, fp, { n_bins: -1 }), /n_bins/);
  assert.throws(() => rank.median(image.reshape(1, ...image.shape)), /dimensions/i);
  assert.deepEqual(out.data, saved);
});

test('overlap checks cover original typed views, not whole buffers or legacy calls', () => {
  const data = Uint8Array.of(3, 8, 4, 1, 11, 22, 33, 44), saved = data.slice();
  const image = data.subarray(0, 4), fp = Uint8Array.of(1, 1, 1);
  const out = new NDArray(data.subarray(1, 5), [4], 'uint8');
  assert.throws(() => rank.maximum(image, fp, out), /overlap/i);
  assert.throws(() => rank.mean(saved.subarray(0, 4), fp, out, image), /overlap/i);
  assert.throws(() => rank.noise_filter(saved.subarray(0, 4), image, out), /overlap/i);
  assert.deepEqual(data, saved);
  const separate = new NDArray(data.subarray(4), [4], 'uint8');
  assert.equal(rank.maximum(image, fp, separate), separate);
  assert.deepEqual(separate.data, Uint8Array.of(8, 8, 8, 4));
  for (const shape of [[2, 2], [2, 1, 2]]) {
    const legacy = new NDArray(image.slice(), shape, 'uint8');
    assert.equal(rank.minimum(legacy, NDArray.ones(shape.map(() => 3), 'bool'), legacy), legacy);
    assert.deepEqual(legacy.data, Uint8Array.of(1, 1, 1, 1));
  }
});
