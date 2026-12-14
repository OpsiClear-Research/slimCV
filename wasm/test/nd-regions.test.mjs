import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV({ numThreads: 2 }); });
after(async () => { await sdk?.destroy(); });

function close(actual, expected) {
  assert.ok(Number.isNaN(expected) ? Number.isNaN(actual)
    : Math.abs(actual - expected) <= 1e-8 * Math.max(1, Math.abs(expected)), `${actual} != ${expected}`);
}

function sameArray(actual, shape, expected) {
  assert.deepEqual(actual.shape, shape);
  assert.equal(actual.size, expected.length);
  for (let i = 0; i < expected.length; ++i) close(actual.data[i], expected[i]);
}

const product = (values) => values.reduce((a, b) => a * b, 1);
const sum = (values) => values.reduce((a, b) => a + b, 0);
const index = (array, point) => sum(point.map((x, d) => x * array.strides[d]));
const byAxis = (points, fn) => points[0].map((_, d) => fn(points.map(p => p[d])));
const mean = (samples, weights) => sum(samples.map((x, i) => x * weights[i])) / sum(weights);

function scene(rank) {
  const shape = rank === 1 ? [10] : [5, 6, 5, 7];
  const points = rank === 1 ? [[1], [3], [4], [7]] : [
    [1, 1, 1, 2], [1, 1, 1, 3], [1, 2, 2, 3], [1, 3, 2, 2], [2, 1, 3, 5], [3, 2, 2, 5], [3, 4, 1, 2],
  ];
  const labels = NDArray.zeros(shape, 'int32');
  labels.data[0] = 3;
  labels.data[labels.size - 1] = -1;
  for (const point of points) labels.data[index(labels, point)] = 1009;
  const lo = byAxis(points, (xs) => Math.min(...xs));
  const hi = byAxis(points, (xs) => Math.max(...xs) + 1);
  const spacing = [0.5, 3, 2, 1.5].slice(0, rank);
  const offset = [7.25, -2, 1, 8].slice(0, rank);
  const local = points.map(p => p.map((x, d) => (x - lo[d]) * spacing[d]));
  return { labels, points, lo, hi, spacing, offset, local };
}

function checkMoments(actual, local, weights, spacing, center, normalized = false) {
  const rank = spacing.length;
  const shape = new Array(rank).fill(4);
  if (weights.length > 1) shape.push(weights.length);
  assert.deepEqual(actual.shape, shape);
  const scale = Math.min(...spacing);
  for (let c = 0; c < weights.length; ++c) {
    const w = weights[c];
    const origin = byAxis(local, xs => center ? mean(xs, w) : 0);
    for (let k = 0; k < 4 ** rank; ++k) {
      const powers = Array.from({ length: rank }, (_, d) => Math.floor(k / 4 ** (rank - d - 1)) % 4);
      const degree = sum(powers);
      let value = sum(local.map((point, i) => w[i] * product(point.map((x, d) => (x - origin[d]) ** powers[d]))));
      if (normalized) value = degree < 2 ? NaN : value / scale ** degree / sum(w) ** (1 + degree / rank);
      close(actual.data[k * weights.length + c], value);
    }
  }
}

function spatial_sizes(mask) { return mask.shape; }
function masked_sum(mask, intensity) {
  assert.deepEqual(mask.shape, intensity.shape);
  return sum(intensity.data);
}

for (const rank of [1, 4]) {
  test(`rank ${rank}: sparse geometry, scaled coordinates and local moments`, () => {
    const { labels, points, lo, hi, spacing, offset, local } = scene(rank);
    const [small, region] = sdk.measure.regionprops(labels, null, true, { spacing, offset });
    assert.deepEqual([small.label, region.label], [3, 1009]);
    assert.deepEqual(region.bbox, [...lo, ...hi]);
    assert.deepEqual(region.slice, lo.map((v, d) => [v, hi[d]]));
    const sizes = hi.map((v, d) => v - lo[d]);
    assert.equal(region.num_pixels, points.length);
    assert.equal(region.area, points.length * product(spacing));
    assert.equal(region.area_bbox, product(sizes) * product(spacing));
    close(region.extent, points.length / product(sizes));
    assert.deepEqual(region.image.shape, sizes);
    assert.equal(sum(region.image.data), points.length);
    for (const p of points) assert.equal(region.image.data[index(region.image, p.map((x, d) => x - lo[d]))], 1);
    sameArray(region.coords, [points.length, rank], points.flatMap(p => p.map((x, d) => x + offset[d])));
    const scaled = points.map(p => p.map((x, d) => x * spacing[d] + offset[d]));
    sameArray(region.coords_scaled, [points.length, rank], scaled.flat());
    const weights = points.map(() => 1);
    const centers = byAxis(local, xs => mean(xs, weights));
    sameArray(region.centroid, [rank], byAxis(scaled, xs => mean(xs, weights)));
    sameArray(region.centroid_local, [rank], centers);
    checkMoments(region.moments, local, [weights], spacing, false);
    checkMoments(region.moments_central, local, [weights], spacing, true);
    checkMoments(region.moments_normalized, local, [weights], spacing, true, true);
    const covariance = (i, j) => mean(local.map(p => (p[i] - centers[i]) * (p[j] - centers[j])), weights);
    const trace = sum(centers.map((_, i) => covariance(i, i)));
    sameArray(region.inertia_tensor, [rank, rank], centers.flatMap((_, i) =>
      centers.map((_, j) => (i === j ? trace : 0) - covariance(i, j))));
    close(sum(region.inertia_tensor_eigvals), (rank - 1) * trace);
    const ball = rank === 1 ? 2 : Math.PI ** 2 / 2;
    close(region.equivalent_diameter_area, 2 * (region.area / ball) ** (1 / rank));
    const block = NDArray.ones(new Array(rank).fill(2), 'int32');
    const [box] = sdk.measure.regionprops(block, null, false, { spacing });
    close(box.axis_major_length, Math.sqrt(rank + 2) * Math.max(...spacing));
    close(box.axis_minor_length, Math.sqrt(rank + 2) * Math.min(...spacing));
  });

  test(`rank ${rank}: trailing channels, masked statistics, weighted moments and expanded tables`, () => {
    const { labels, points, lo, hi, spacing, offset, local } = scene(rank);
    const intensity = NDArray.zeros([...labels.shape, 2], 'float64');
    intensity.data.fill(10000);
    const weights = [points.map((_, i) => i + 1), points.map((_, i) => (points.length - i) ** 2)];
    points.forEach((p, i) => {
      for (let c = 0; c < 2; ++c) intensity.data[index(intensity, p) + c] = weights[c][i];
    });
    const options = { spacing, offset, separator: ':', extra_properties: [spatial_sizes, masked_sum] };
    const [, region] = sdk.measure.regionprops(labels, intensity, true, options);
    const sizes = hi.map((v, d) => v - lo[d]);
    assert.deepEqual(region.spatial_sizes, sizes);
    assert.deepEqual(region.image_intensity.shape, [...sizes, 2]);
    sameArray(region.masked_sum, [2], weights.map(sum));
    sameArray(region.intensity_mean, [2], weights.map(w => sum(w) / w.length));
    sameArray(region.intensity_max, [2], weights.map(w => Math.max(...w)));
    sameArray(region.intensity_min, [2], weights.map(w => Math.min(...w)));
    sameArray(region.intensity_median, [2], weights.map(w => {
      const a = [...w].sort((x, y) => x - y);
      return (a[Math.floor(a.length / 2)] + a[Math.floor((a.length - 1) / 2)]) / 2;
    }));
    sameArray(region.intensity_std, [2], weights.map(w => {
      const m = sum(w) / w.length;
      return Math.sqrt(sum(w.map(x => (x - m) ** 2)) / w.length);
    }));
    const centers = byAxis(local, xs => weights.map(w => mean(xs, w)));
    sameArray(region.centroid_weighted_local, [rank, 2], centers.flat());
    sameArray(region.centroid_weighted, [rank, 2], centers.flatMap((pair, d) =>
      pair.map(x => x + lo[d] * spacing[d] + offset[d])));
    checkMoments(region.moments_weighted, local, weights, spacing, false);
    checkMoments(region.moments_weighted_central, local, weights, spacing, true);
    checkMoments(region.moments_weighted_normalized, local, weights, spacing, true, true);
    const properties = ['label', 'bbox', 'coords', 'image', 'image_intensity', 'slice', 'num_pixels',
      'intensity_mean', 'centroid_weighted', 'inertia_tensor', 'moments', 'moments_weighted'];
    const table = sdk.measure.regionprops_table(labels, intensity, properties, options);
    sameArray(table.label, [2], [3, 1009]);
    sameArray(table[`bbox:${2 * rank - 1}`], [2], [1, hi.at(-1)]);
    sameArray(table.num_pixels, [2], [1, points.length]);
    assert.deepEqual(table.image[1], region.image);
    assert.deepEqual(table.image_intensity[1], region.image_intensity);
    assert.deepEqual(table.slice[1], region.slice);
    sameArray(table.coords[1], [points.length, rank], points.flat());
    close(table[`spatial_sizes:${rank - 1}`].data[1], sizes.at(-1));
    close(table['masked_sum:1'].data[1], sum(weights[1]));
    close(table['intensity_mean:0'].data[1], sum(weights[0]) / points.length);
    close(table[`centroid_weighted:${rank - 1}:1`].data[1], centers.at(-1)[1] + spacing.at(-1) * lo.at(-1));
    close(table[`inertia_tensor:0:${rank - 1}`].data[1], region.inertia_tensor.data[rank - 1]);
    close(table['moments' + ':1'.repeat(rank)].data[1], sum(local.map(product)));
    close(table['moments_weighted' + ':1'.repeat(rank + 1)].data[1],
      sum(local.map((p, i) => weights[1][i] * product(p))));
    const empty = sdk.measure.regionprops_table(NDArray.zeros(labels.shape, 'int32'), intensity, properties, options);
    assert.deepEqual(Object.keys(empty), Object.keys(table));
    for (const [key, value] of Object.entries(empty)) {
      if (Array.isArray(table[key])) assert.deepEqual(value, []);
      else {
        assert.deepEqual(value.shape, [0]);
        assert.equal(value.dtype, table[key].dtype);
      }
    }
    const mono = NDArray.ones(labels.shape, 'uint8');
    const [single] = sdk.measure.regionprops(labels, mono);
    const [channel] = sdk.measure.regionprops(labels, mono.reshape(...labels.shape, 1));
    assert.equal(single.intensity_mean, 1);
    sameArray(channel.intensity_mean, [1], [1]);
    assert.deepEqual(channel.moments_weighted.shape, [...new Array(rank).fill(4), 1]);
  });

  test(`rank ${rank}: reject planar measurements and invalid axes`, () => {
    const { labels } = scene(rank);
    const [reg] = sdk.measure.regionprops(labels);
    for (const key of ['eccentricity', 'orientation', 'perimeter', 'perimeter_crofton', 'moments_hu', 'moments_weighted_hu']) {
      assert.throws(() => reg[key], /2D/);
      assert.throws(() => sdk.measure.regionprops_table(labels, null, [key]), /2D/);
    }
    assert.throws(() => reg.intensity_mean, /intensity/);
    assert.throws(() => sdk.measure.regionprops(labels.astype('bool')), /integer/i);
    assert.throws(() => sdk.measure.regionprops(labels.astype('float64')), /integer/i);
    assert.throws(() => sdk.measure.regionprops(labels, NDArray.ones([...labels.shape, 2, 2])), /shape/i);
    assert.throws(() => sdk.measure.regionprops(labels, NDArray.ones([1, ...labels.shape])), /shape/i);
    assert.throws(() => sdk.measure.regionprops(labels, null, true, { offset: [] }), /offset/i);
    assert.throws(() => sdk.measure.regionprops_table(labels, null, ['area'], { spacing: [] }), /spacing/i);
  });
}

test('line intervals, 4D cavities, singleton axes and sparse unsigned labels', () => {
  const [line] = sdk.measure.regionprops(Int32Array.of(0, 3, 3, 0, 3, 0, 0, 3), null, true, { spacing: 2 });
  assert.equal(line.euler_number, 3);
  assert.equal(line.area_filled, 14);
  assert.equal(line.area_convex, 14);
  assert.equal(line.feret_diameter_max, 14);
  close(line.solidity, 4 / 7);
  const labels = NDArray.ones([3, 3, 3, 3], 'uint8');
  labels.data[40] = 0;
  const [shell] = sdk.measure.regionprops(labels, null, true, { spacing: [2, 3, 4, 5] });
  assert.equal(shell.euler_number, 0);
  assert.equal(shell.area_filled, 81 * 120);
  assert.deepEqual(shell.image_filled, NDArray.ones(labels.shape, 'bool'));
  labels.data[0] = 0;
  const [opened] = sdk.measure.regionprops(labels);
  assert.deepEqual(opened.image_filled, labels.astype('bool'));
  for (const key of ['solidity', 'area_convex', 'image_convex', 'feret_diameter_max'])
    assert.throws(() => opened[key], /only/);
  const sparse = new NDArray(Uint32Array.of(0xffffffff, 3, 0, 0xffffffff), [1, 2, 1, 2], 'uint32');
  const [, large] = sdk.measure.regionprops(sparse);
  sameArray(large.coords, [2, 4], [0, 0, 0, 0, 0, 1, 0, 1]);
  assert.equal(large.euler_number, 1);
  const table = sdk.measure.regionprops_table(sparse);
  sameArray(table.label, [2], [3, 0xffffffff]);
  sameArray(table['bbox-7'], [2], [2, 2]);
  const unsafe = new NDArray(BigUint64Array.of(2n ** 53n + 1n), [1], 'uint64');
  assert.throws(() => sdk.measure.regionprops(unsafe), /safe integer range/);
  assert.throws(() => sdk.measure.regionprops_table(unsafe), /safe integer range/);
  for (const shape of [[], [1, 1, 1, 1, 1]])
    assert.throws(() => sdk.measure.regionprops(NDArray.ones(shape, 'int32')), /1 to 4/);
});
