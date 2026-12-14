import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV({ numThreads: 2 }); });
after(async () => { await sdk?.destroy(); });

function close(actual, expected, tolerance = 2e-12) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} != ${expected}`);
}

function signals(shape) {
  const length = shape.reduce((a, b) => a * b);
  const x = Float64Array.from({ length }, (_, i) => ((i * 19 + i * i * 3) % 79 + 1) / 128);
  const y = Float64Array.from({ length }, (_, i) => ((i * 13 + i * i * 7) % 97 + 1) / 128);
  return [new NDArray(x, shape, 'float64'), new NDArray(y, shape, 'float64')];
}

// Directly enumerate every tap, independently of the separable axis filters.
function reference(x, y, options) {
  const pad = (options.win_size - 1) / 2;
  const volume = options.win_size ** x.ndim;
  const norm = options.use_sample_covariance === false ? 1 : volume / (volume - 1);
  const c1 = ((options.K1 ?? .01) * options.data_range) ** 2;
  const c2 = ((options.K2 ?? .03) * options.data_range) ** 2;
  const full = new Float64Array(x.size);
  let sum = 0, count = 0;
  for (let i = 0; i < x.size; ++i) {
    const center = x.shape.map((n, axis) => Math.floor(i / x.strides[axis]) % n);
    let a = 0, b = 0, aa = 0, bb = 0, ab = 0, total = 0;
    function visit(axis, offset, weight) {
      if (axis === x.ndim) {
        const u = x.data[offset], v = y.data[offset];
        a += u * weight;
        b += v * weight;
        aa += u * u * weight;
        bb += v * v * weight;
        ab += u * v * weight;
        total += weight;
        return;
      }
      const n = x.shape[axis];
      for (let k = -pad; k <= pad; ++k) {
        const j = center[axis] + k;
        const reflected = j < 0 ? -j - 1 : j >= n ? 2 * n - j - 1 : j;
        const w = options.gaussian_weights ? Math.exp(-.5 * (k / options.sigma) ** 2) : 1;
        visit(axis + 1, offset + reflected * x.strides[axis], weight * w);
      }
    }
    visit(0, 0, 1);
    a /= total;
    b /= total;
    const vx = (aa / total - a * a) * norm;
    const vy = (bb / total - b * b) * norm;
    const cov = (ab / total - a * b) * norm;
    full[i] = ((2 * a * b + c1) * (2 * cov + c2)) / ((a * a + b * b + c1) * (vx + vy + c2));
    if (center.every((p, axis) => p >= pad && p < x.shape[axis] - pad)) {
      sum += full[i];
      ++count;
    }
  }
  return { score: sum / count, full };
}

for (const shape of [[11], [4, 6, 5], [3, 5, 4, 6]]) {
  test(`${shape.length}D SSIM uses the whole window volume and crops every axis`, () => {
    const [x, y] = signals(shape);
    for (const extra of [{}, { use_sample_covariance: false }, { gaussian_weights: true, sigma: .7, K1: .05 }]) {
      const options = { win_size: 3, data_range: 1, ...extra };
      const expected = reference(x, y, options);
      close(sdk.metrics.structural_similarity(x, y, options), expected.score);
      const [score, grad, map] = sdk.metrics.structural_similarity(x, y, { ...options, gradient: true, full: true });
      close(score, expected.score);
      assert.deepEqual(map.shape, shape);
      assert.deepEqual(grad.shape, shape);
      map.data.forEach((v, i) => close(v, expected.full[i]));
      for (const i of [0, Math.floor(x.size / 2), x.size - 1]) {
        const saved = y.data[i], step = 1e-5;
        y.data[i] = saved + step;
        const upper = sdk.metrics.structural_similarity(x, y, options);
        y.data[i] = saved - step;
        const lower = sdk.metrics.structural_similarity(x, y, options);
        y.data[i] = saved;
        close(grad.data[i], (upper - lower) / (2 * step), 2e-7);
      }
    }
  });
}

test('integer signals keep the default data range, window, and separate map and gradient results', () => {
  const x = new NDArray(Uint8Array.of(8, 24, 145, 7, 22, 77, 1, 51, 205), [9], 'uint8');
  const y = new NDArray(Uint8Array.of(9, 1, 77, 22, 230, 5, 6, 128, 6), [9], 'uint8');
  const expected = reference(x, y, { win_size: 7, data_range: 255 });
  close(sdk.metrics.structural_similarity(x, y), expected.score);
  const [fullScore, map] = sdk.metrics.structural_similarity(x, y, { full: true });
  const [gradScore, grad] = sdk.metrics.structural_similarity(x, y, { gradient: true });
  close(fullScore, expected.score);
  close(gradScore, expected.score);
  map.data.forEach((value, i) => close(value, expected.full[i]));
  const values = Float64Array.from(y.data);
  const precise = new NDArray(values, [9], 'float64');
  values[3] += .001;
  const plus = reference(x, precise, { win_size: 7, data_range: 255 }).score;
  values[3] -= .002;
  const minus = reference(x, precise, { win_size: 7, data_range: 255 }).score;
  close(grad.data[3], (plus - minus) / .002, 1e-9);
});

test('SSIM retains four spatial axes around an explicit channel axis', () => {
  const shape = [3, 4, 5, 3];
  const [x, y] = signals(shape);
  const a = new Float64Array(x.size * 2), b = new Float64Array(a.length);
  a.set(x.data);
  a.set(x.data, x.size);
  b.set(y.data);
  b.set(x.data, x.size);
  const first = new NDArray(a, [2, ...shape], 'float64').moveaxis(0, 1);
  const second = new NDArray(b, [2, ...shape], 'float64').moveaxis(0, 1);
  const options = { win_size: 3, data_range: 1, gradient: true, full: true };
  const [single, g, s] = sdk.metrics.structural_similarity(x, y, options);
  const [score, grad, map] = sdk.metrics.structural_similarity(first, second, { ...options, channel_axis: -4 });
  close(score, (single + 1) / 2);
  assert.deepEqual(grad.shape, first.shape);
  assert.deepEqual(map.shape, first.shape);
  const grads = grad.moveaxis(1, 0).data, maps = map.moveaxis(1, 0).data;
  for (let i = 0; i < x.size; ++i) {
    close(grads[i], g.data[i]);
    close(maps[i], s.data[i]);
    close(grads[i + x.size], 0);
    close(maps[i + x.size], 1);
  }
});

test('4D blur estimates are reduced over the asymmetric interior in every direction', () => {
  const shape = [4, 5, 6, 7];
  const image = NDArray.zeros(shape);
  const rgb = new Float64Array(image.size * 3);
  for (let i = 0; i < image.size; ++i) {
    const value = shape.reduce((sum, n, axis) => sum + Math.floor(i / image.strides[axis]) % n, 0);
    image.data[i] = value;
    rgb.fill(value, i * 3, i * 3 + 3);
  }
  const channels = new NDArray(rgb, [...shape, 3], 'float64').moveaxis(-1, 0);
  for (const [input, axis] of [[image, null], [channels, 0]]) {
    const actual = sdk.measure.blur_effect(input, 3, axis, null);
    assert.equal(actual.length, 4);
    for (let d = 0; d < 4; ++d) close(actual[d], 1 - 1 / (6 * (shape[d] - 3)));
  }
});

test('SSIM checks every extent before filtering', () => {
  const [x, y] = signals([4, 5, 2, 6]);
  assert.throws(() => sdk.metrics.structural_similarity(x, y, { win_size: 3 }), /extent/);
  assert.throws(() => sdk.metrics.structural_similarity(x, y, { win_size: 2 }), /odd/);
  const [tooMany] = signals([3, 3, 3, 3, 3]);
  assert.throws(() => sdk.metrics.structural_similarity(tooMany, tooMany, { win_size: 3 }), /spatial/);
});
