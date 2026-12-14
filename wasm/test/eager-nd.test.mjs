import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV({ numThreads: 2 }); });
after(async () => { await sdk?.destroy(); });

const shapes = [[7], [4, 6], [3, 4, 3], [2, 3, 4, 3]];
const smooth = {
  sobel: [1 / 4, 2 / 4, 1 / 4],
  prewitt: [1 / 3, 1 / 3, 1 / 3],
  scharr: [3 / 16, 10 / 16, 3 / 16],
};

function image(shape, dtype = 'float64') {
  const a = NDArray.zeros(shape, dtype);
  for (let i = 0; i < a.size; ++i) {
    const v = (181 + 31 * i + 17 * i * i) % 251;
    a.data[i] = dtype === 'uint8' ? v : dtype === 'uint16' ? 257 * v : v / 250;
  }
  return a;
}

function check(actual, shape, expected, dtype = 'float64') {
  assert.deepEqual(actual.shape, shape);
  assert.equal(actual.dtype, dtype);
  assert.equal(actual.data.length, expected.length);
  const tol = dtype === 'float32' ? 5e-7 : 2e-13;
  for (let i = 0; i < expected.length; ++i) {
    assert.ok(Math.abs(actual.data[i] - expected[i]) <= tol * Math.max(1, Math.abs(expected[i])),
      `[${shape}] at ${i}: ${actual.data[i]} != ${expected[i]}`);
  }
}

function index(x, n, mode) {
  if (x >= 0 && x < n) return x;
  if (mode === 'constant') return -1;
  if (mode === 'wrap') return ((x % n) + n) % n;
  if (mode === 'nearest' || mode === 'edge' || n === 1) return x < 0 ? 0 : n - 1;
  const repeat = mode === 'reflect' ? 1 : 0;
  while (x < 0 || x >= n) x = x < 0 ? -x - repeat : 2 * (n - 1) - x + repeat;
  return x;
}

// Direct Cartesian-product stencil: no separable passes, flattened image
// interpretation or call to another SDK filter in the numerical reference.
function correlate(a, kernels, mode = 'reflect', cval = 0, preserve = false) {
  const scale = preserve ? 1 : ({ uint8: 255, uint16: 65535 }[a.dtype] ?? 1);
  const modes = Array.isArray(mode) ? mode : a.shape.map(() => mode);
  const taps = kernels.reduce((terms, weights) => terms.flatMap(([offsets, weight]) =>
    weights.map((w, i) => [[...offsets, i - Math.floor(weights.length / 2)], weight * w])
      .filter(([, w]) => w !== 0)), [[[], 1]]);
  const pos = new Array(a.ndim);
  return Array.from(a.data, (_, i) => {
    for (let d = a.ndim - 1; d >= 0; --d) {
      pos[d] = i % a.shape[d];
      i = Math.floor(i / a.shape[d]);
    }
    let sum = 0;
    for (const [offsets, weight] of taps) {
      let address = 0;
      for (let d = 0; d < pos.length; ++d) {
        const coord = index(pos[d] + offsets[d], a.shape[d], modes[d]);
        if (coord < 0) { address = -1; break; }
        address = address * a.shape[d] + coord;
      }
      sum += weight * (address < 0 ? cval : a.data[address] / scale);
    }
    return sum;
  });
}

function gradient(a, name, axis = null, mode = 'reflect', cval = 0) {
  const component = d => correlate(a, a.shape.map((_, k) => k === d ? [-1, 0, 1] : smooth[name]), mode, cval);
  if (axis !== null || a.ndim === 1) return component(axis ?? 0);
  const gradients = a.shape.map((_, d) => component(d));
  return gradients[0].map((_, i) => Math.sqrt(gradients.reduce((s, g) => s + g[i] ** 2, 0) / a.ndim));
}

function gaussianWeights(sigma, truncate = 4) {
  if (sigma === 0) return [1];
  const r = Math.floor(sigma * truncate + 0.5);
  const weights = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-0.5 * ((i - r) / sigma) ** 2));
  const sum = weights.reduce((a, b) => a + b);
  return weights.map(w => w / sum);
}

for (const shape of shapes) {
  test(`eager ${shape.length}D signed components and full spatial response`, () => {
    for (const dtype of ['uint8', 'uint16', 'float32', 'float64']) {
      const a = image(shape, dtype);
      const out = dtype === 'float32' ? dtype : 'float64';
      for (const name of Object.keys(smooth)) {
        check(sdk.filters[name](a), shape, gradient(a, name), out);
        for (let d = 0; d < a.ndim; ++d) {
          const expected = gradient(a, name, d);
          check(sdk.filters[name](a, null, d), shape, expected, out);
          check(sdk.filters[name](a, null, d - a.ndim), shape, expected, out);
        }
      }
    }
  });

  test(`eager ${shape.length}D Gaussian, DoG and unsharp mask mix spatial neighbors`, () => {
    const a = image(shape);
    const low = correlate(a, shape.map(() => gaussianWeights(0.36)));
    const high = correlate(a, shape.map(() => gaussianWeights(0.54)));
    check(sdk.filters.gaussian(a, 0.54, 'reflect'), shape, high);
    check(sdk.filters.difference_of_gaussians(a, 0.36, 0.54, 'reflect'), shape, low.map((v, i) => v - high[i]));
    check(sdk.filters.unsharp_mask(a, 0.36, 0.65, true), shape, low.map((v, i) => a.data[i] + 0.65 * (a.data[i] - v)));
  });

  test(`eager ${shape.length}D grayscale, invert and exposure retain all spatial dimensions`, () => {
    const rgb = image([...shape, 3], 'uint8');
    const gray = Array.from({ length: rgb.size / 3 }, (_, i) =>
      (0.2125 * rgb.data[3 * i] + 0.7154 * rgb.data[3 * i + 1] + 0.0721 * rgb.data[3 * i + 2]) / 255);
    check(sdk.color.rgb2gray(rgb), shape, gray);
    check(sdk.color.rgb2gray(rgb.moveaxis(-1, 0), { channel_axis: 0 }), shape, gray);
    check(direct('smokeRgb2Gray', rgb), shape, gray);
    const a = image(shape);
    check(sdk.util.invert(a), shape, a.data.map(x => 1 - x));
    check(sdk.exposure.adjust_gamma(a, 2), shape, a.data.map(x => x ** 2));
    check(sdk.exposure.adjust_log(a), shape, a.data.map(x => Math.log2(1 + x)));
    check(sdk.exposure.adjust_sigmoid(a, 0.4, 3), shape, a.data.map(x => 1 / (1 + Math.exp(3 * (0.4 - x)))));
    check(sdk.exposure.rescale_intensity(a, [0, 1], [-2, 2]), shape, a.data.map(x => x * 4 - 2));
  });
}

test('a decreasing line stays negative, including at reflected endpoints', () => {
  for (const name of Object.keys(smooth)) {
    check(sdk.filters[name]([8, 5, 4, -2, -6]), [5], [-3, -4, -7, -10, -4]);
  }
  const a = image([2, 3, 4]);
  for (const axis of [3, -4, 1.5, NaN]) assert.throws(() => sdk.filters.sobel(a, null, axis), /axis/);
  check(sdk.filters.scharr(NDArray.zeros([3, 0, 4], 'float32')), [3, 0, 4], [], 'float32');
});

test('edge borders include nonzero constant corners, singleton axes and higher-rank inputs', () => {
  for (const shape of [[6], [3, 5], [3, 4, 3], [2, 1, 3, 4], [2, 1, 3, 2, 1]]) {
    const a = image(shape, 'uint8');
    for (const mode of ['constant', 'wrap', 'mirror', 'nearest', 'edge']) {
      for (const axis of [null, 0, a.ndim - 1]) {
        check(sdk.filters.scharr(a, null, axis, mode, 0.625), shape, gradient(a, 'scharr', axis, mode, 0.625));
      }
    }
  }
});

test('edge mask erosion includes diagonal neighbors and precedes broadcasting', () => {
  const shape = [4, 4, 4, 4];
  const a = new NDArray(Float64Array.from({ length: 256 }, (_, i) => i), shape, 'float64');
  for (let rank = 1; rank <= a.ndim; ++rank) {
    const mask = NDArray.ones(shape.slice(-rank), 'uint8');
    mask.data[0] = 0;
    const expected = a.data.map((_, i) => {
      const coords = mask.shape.map((_, d) => Math.floor(i / (4 ** d)) % 4);
      return coords.every(x => x === 1 || x === 2) && coords.includes(2) ? 2 : 0;
    });
    check(sdk.filters.sobel(a, mask, 3), shape, expected);
  }
  assert.throws(() => sdk.filters.sobel(a, NDArray.ones([3, 3])));
});

test('2D Gaussian preserves scalar rounding across vector blocks, wrap halos and tails', () => {
  // A periodic five-column image has the same neighborhoods when tiled.
  // Its original width forces scalar evaluation on both axes.
  for (const [src, dst, sigma, preserve] of [
    ['uint8', 'float64', [1, 1], false],
    ['uint8', 'float32', [1, 0], false],
    ['uint8', 'float64', [0, 1], true],
    ['float32', 'float32', [1, 1], false],
    ['float32', 'float64', [1, 0.6], false],
    ['float64', 'float32', [1, 1], false],
    ['float64', 'float64', [0, 1], false],
  ]) {
    const small = image([7, 5], src), tiled = NDArray.zeros([7, 25], src);
    for (let i = 0; i < tiled.size; ++i) tiled.data[i] = small.data[5 * Math.floor(i / 25) + i % 5];
    const blur = (a, out) => sdk.filters.gaussian(a, sigma, 'wrap', 0, preserve, 3, null, out);
    const expected = blur(small, NDArray.zeros(small.shape, dst));
    check(expected, small.shape, correlate(small, sigma.map(s => gaussianWeights(s, 3)), 'wrap', 0, preserve), dst);
    const out = src === dst ? tiled : NDArray.zeros(tiled.shape, dst);
    assert.equal(blur(tiled, out), out);
    for (let i = 0; i < out.size; ++i) {
      assert.equal(out.data[i], expected.data[5 * Math.floor(i / 25) + i % 5], `${src} -> ${dst} at ${i}`);
    }
  }
});

test('Gaussian keeps constant padding in double precision with a float32 intermediate', () => {
  const a = NDArray.zeros([3, 21], 'float64');
  const out = NDArray.zeros(a.shape, 'float32');
  const cval = 1 + 2 ** -24;
  const sigma = [0.6, 1];
  const kernels = sigma.map(s => gaussianWeights(s, 3));
  const middle = sdk.filters.gaussian(a, [sigma[0], 0], 'constant', cval, false, 3, null, out).copy();
  const expected = correlate(middle, [[1], kernels[1]], 'constant', cval);
  const actual = sdk.filters.gaussian(a, sigma, 'constant', cval, false, 3, null, out);
  assert.deepEqual(actual.data, Float32Array.from(expected));
});

test('Gaussian honors per-axis sigmas, borders, channel exclusion and explicit output dtype', () => {
  const a = image([2, 3, 2, 4, 3], 'uint8');
  const sigma = [0.6, 0, 0.8, 0.45];
  const mode = ['mirror', 'nearest', 'wrap', 'constant', 'reflect'];
  const out = NDArray.zeros(a.shape, 'float32');
  const actual = sdk.filters.gaussian(a, { sigma, mode, cval: 0.375, truncate: 2, channel_axis: -1, out });
  assert.equal(actual, out);
  check(actual, a.shape, correlate(a, [...sigma, 0].map(s => gaussianWeights(s, 2)), mode, 0.375), 'float32');
});

// Exercise the pre-existing Embind entry points as well as the public wrappers.
function direct(name, a, ...args) {
  const input = sdk.toHeapArray(a);
  const shape = new sdk.raw.VectorDouble();
  try {
    for (const extent of a.shape) shape.push_back(extent);
    const code = { uint8: 1, float32: 9, float64: 10 }[a.dtype];
    const result = sdk.raw[name](input.ptr, code, shape, ...args);
    try {
      const dims = Array.from({ length: result.ndim() }, (_, d) => result.shapeAt(d));
      const dtype = { 9: 'float32', 10: 'float64' }[result.dtypeCode()];
      const ArrayType = dtype === 'float32' ? Float32Array : Float64Array;
      const data = new ArrayType(sdk.raw.HEAPU8.buffer, result.dataPtr(), result.numel());
      return new NDArray(data.slice(), dims, dtype);
    } finally { result.delete(); }
  } finally { shape.delete(); input.dispose(); }
}

test('direct Gaussian and Sobel bindings retain spatial shape, normalization and precision', () => {
  for (const shape of shapes) {
    for (const dtype of ['uint8', 'float32', 'float64']) {
      const a = image(shape, dtype);
      const out = dtype === 'float32' ? dtype : 'float64';
      check(direct('smokeSobel2D', a), shape, gradient(a, 'sobel'), out);
      const kernels = shape.map(() => gaussianWeights(0.7, 2));
      for (const preserve of dtype === 'uint8' ? [true, false] : [false]) {
        const expected = correlate(a, kernels, 'nearest', 0, preserve);
        check(direct('smokeGaussian2D', a, 0.7, 'nearest', 2, preserve), shape, expected, out);
        check(sdk.filters.gaussian(a, 0.7, 'nearest', 0, preserve, 2), shape, expected, out);
      }
    }
  }
  assert.throws(() => direct('smokeSobel2D', image([1, 1, 2, 3, 4])));
  for (const shape of [[3], [4, 2], [1, 1, 2, 3, 1, 3]]) {
    assert.throws(() => direct('smokeRgb2Gray', image(shape)));
  }
});
