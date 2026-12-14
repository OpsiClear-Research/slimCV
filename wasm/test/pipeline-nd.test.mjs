import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV({ numThreads: 2 }); });
after(async () => { await sdk?.destroy(); });

const volume = shape => shape.reduce((a, b) => a * b, 1);
const layouts = [[60], [12, 5], [3, 4, 5], [4, 3, 5], [2, 2, 3, 5], [3, 4, 5, 1], [2, 5, 2, 3]];

function bytes(shape) {
  return new NDArray(Uint8Array.from({ length: volume(shape) }, (_, i) => i * 43 + i * i * 17 + (i % 7) * 5 + 11),
    shape, 'uint8');
}

function close(actual, shape, expected, dtype = 'float64') {
  assert.deepEqual(actual.shape, shape);
  assert.equal(actual.dtype, dtype);
  assert.equal(actual.data.length, expected.length);
  const tolerance = dtype === 'float32' ? 2e-6 : 2e-12;
  for (let i = 0; i < expected.length; ++i) {
    assert.ok(Math.abs(actual.data[i] - expected[i]) <= tolerance,
      `${dtype}[${shape}] at ${i}: ${actual.data[i]} != ${expected[i]}`);
  }
}

// Independent correlation along one true spatial axis, including repeated
// reflection for kernels wider than the signal or singleton axes.
function correlate(data, shape, axis, weights, mode = 'reflect') {
  const stride = volume(shape.slice(axis + 1)), n = shape[axis];
  return data.map((_, i) => {
    const center = Math.floor(i / stride) % n;
    return weights.reduce((sum, weight, tap) => {
      let at = center + tap - (weights.length >> 1);
      if (mode === 'nearest') at = Math.max(0, Math.min(n - 1, at));
      else while (at < 0 || at >= n) at = at < 0 ? -at - 1 : 2 * n - 1 - at;
      return sum + weight * data[i + (at - center) * stride];
    }, 0);
  });
}

function gaussian(data, shape, mode, sigma = 1.1, truncate = 2.5) {
  const radius = Math.round(sigma * truncate);
  const weights = Array.from({ length: 2 * radius + 1 }, (_, i) => Math.exp(-0.5 * ((i - radius) / sigma) ** 2));
  const sum = weights.reduce((a, b) => a + b);
  const kernel = weights.map(w => w / sum);
  return shape.reduce((x, _, axis) => correlate(x, shape, axis, kernel, mode), data);
}

const smooth = [[1 / 4, 1 / 2, 1 / 4], [1 / 3, 1 / 3, 1 / 3], [3 / 16, 10 / 16, 3 / 16]];
function gradient(data, shape, kernel) {
  const parts = shape.map((_, direction) => shape.reduce((x, _, axis) =>
    correlate(x, shape, axis, axis === direction ? [-1, 0, 1] : kernel), data));
  if (parts.length === 1) return parts[0];
  return data.map((_, i) => Math.sqrt(parts.reduce((sum, part) => sum + part[i] ** 2, 0) / parts.length));
}

function luma(data, scale = 1 / 255) {
  return Float64Array.from({ length: data.length / 3 }, (_, i) =>
    (0.2125 * data[i * 3] + 0.7154 * data[i * 3 + 1] + 0.0721 * data[i * 3 + 2]) * scale);
}

test('all spatial axes contribute to Gaussian and signed 1D or magnitude ND derivatives', () => {
  const p = sdk.pipeline(), x = p.input();
  const plan = p.compile(p.gaussian(x, 1.1, 'reflect', 2.5), p.gaussian(x, 1.1, 'nearest', 2.5),
    p.sobel(x), p.prewitt(x), p.scharr(x));
  p.dispose();
  try {
    for (const shape of [[1], ...layouts]) {
      const input = bytes(shape);
      for (const img of [input, new NDArray(Float32Array.from(input.data, v => v / 255), shape, 'float32')]) {
        const dtype = img.dtype === 'uint8' ? 'float64' : 'float32';
        const data = Float64Array.from(img.data, v => img.dtype === 'uint8' ? v / 255 : v);
        const [reflect, nearest, ...edges] = plan.run(img);
        close(reflect, shape, gaussian(data, shape, 'reflect'), dtype);
        close(nearest, shape, gaussian(data, shape, 'nearest'), dtype);
        edges.forEach((edge, i) => close(edge, shape, gradient(data, shape, smooth[i]), dtype));
      }
    }
    for (const edge of plan.run(Float64Array.of(4, 3, 1)).slice(2)) {
      assert.deepEqual(edge.data, Float64Array.of(-1, -3, -2));
    }
  } finally { plan.dispose(); }
});

test('Gaussian precision is opt-in and distinct on shared float32 inputs', () => {
  const shape = [7, 11], data = Float32Array.from(bytes(shape).data, x => x / 255);
  const img = new NDArray(data, shape, 'float32');
  const p = sdk.pipeline(), x = p.input();
  for (const invalid of ['auto', true, null]) {
    assert.throws(() => p.gaussian(x, 1, 'nearest', 4, invalid), /precision/i);
  }
  const plan = p.compile(p.gaussian(x, 1.1, 'reflect', 2.5), p.gaussian(x, 1.1, 'reflect', 2.5, 'precise'),
    p.gaussian(x, 1.1, 'reflect', 2.5, 'fast'), p.gaussian(x, 1.1, 'nearest', 2.5, 'fast'));
  p.dispose();
  try {
    const [standard, precise, reflect, nearest] = plan.run(img);
    assert.deepEqual(standard, precise);
    assert.notDeepEqual(reflect.data, precise.data);
    close(reflect, shape, gaussian(Float64Array.from(data), shape, 'reflect'), 'float32');
    close(nearest, shape, gaussian(Float64Array.from(data), shape, 'nearest'), 'float32');
    assert.match(plan.explain(), /fast/i);
  } finally { plan.dispose(); }
});

test('fast Gaussian checks the input at the transform, even for sigma zero', () => {
  const p = sdk.pipeline(), x = p.input();
  const identity = p.compile(p.gaussian(x, 0, 'nearest', 4, 'fast'));
  const cast = p.compile(p.gaussian(p.float32(x), 0, 'reflect', 4, 'fast'));
  p.dispose();
  const img = bytes([3, 4]), out = sdk.allocHeapArray(img.shape, 'float32');
  try {
    for (const input of [img, img.astype('float64')]) {
      assert.throws(() => identity.run(input), /float32|f32/i);
    }
    assert.throws(() => identity.runInto(out, bytes([2, 2, 3]).astype('float32')), /2D|spatial|rank/i);
    assert.deepEqual(identity.run(img.astype('float32')), img.astype('float32'));
    assert.equal(cast.runInto(out, img), out);
    assert.deepEqual(out.data, Float32Array.from(img.data));
  } finally { identity.dispose(); cast.dispose(); out.dispose(); }
});

test('RGB consumes only the last axis, including 4D spatial input, with direct heap results', () => {
  const p = sdk.pipeline(), x = p.input(), gray = p.rgb2gray(x);
  const edge = p.sobel(p.gaussian(gray, 1.1, 'reflect', 2.5));
  const chain = p.compile(edge), split = p.compile(gray, edge, p.invert(p.greater(edge, 0.05)));
  p.dispose();
  try {
    for (const shape of layouts) {
      const image = bytes([...shape, 3]), heap = sdk.toHeapArray(image), out = sdk.allocHeapArray(shape, 'float64');
      try {
        const expected = luma(image.data);
        const [gray, result, mask] = split.run(image);
        close(gray, shape, expected);
        close(result, shape, gradient(gaussian(expected, shape, 'reflect'), shape, smooth[0]));
        assert.deepEqual(mask, new NDArray(Uint8Array.from(result.data, v => v <= 0.05), shape, 'bool'));
        assert.equal(chain.runInto(out, heap), out);
        assert.deepEqual(out.toNDArray(), result);
      } finally { out.dispose(); heap.dispose(); }
    }
    for (const shape of [[3], [4, 1], [2, 3, 4], [1, 2, 1, 2, 3, 3]]) {
      assert.throws(() => chain.run(bytes(shape)), /rgb|channel|shape/i);
    }
  } finally { chain.dispose(); split.dispose(); }
});

test('the same external or native intermediate can feed RGB and spatial branches', () => {
  const p = sdk.pipeline(), x = p.input(), inverted = p.invert(x);
  const gray = p.rgb2gray(x), nested = p.rgb2gray(inverted);
  const mixed = p.compile(gray, inverted, nested, p.sobel(inverted), p.float32(x), gray);
  const direct = p.compile(nested), twice = p.compile(p.rgb2gray(gray));
  p.dispose();
  try {
    for (const shape of [[5], [2, 4], [2, 3, 4]]) {
      const raw = [...shape, 3], img = bytes(raw), heap = sdk.toHeapArray(img), out = sdk.allocHeapArray(shape, 'float64');
      const neg = img.data.map(x => 255 - x);
      try {
        for (const source of [img, heap]) {
          const [first, flipped, second, edge, cast, again] = mixed.run(source);
          assert.equal(first, again);
          close(first, shape, luma(img.data));
          assert.deepEqual(flipped, new NDArray(neg, raw, 'uint8'));
          close(second, shape, luma(neg));
          close(edge, raw, gradient(Float64Array.from(neg, x => x / 255), raw, smooth[0]));
          assert.deepEqual(cast, img.astype('float32'));
          assert.equal(direct.runInto(out, source), out);
          assert.deepEqual(out.toNDArray(), second);
        }
      } finally { heap.dispose(); out.dispose(); }
    }
    const rgb = bytes([2, 3, 3]);
    close(twice.run(rgb), [2], luma(luma(rgb.data), 1));
    assert.throws(() => twice.run(bytes([3, 2, 3])), /rgb|channel/i);
  } finally { mixed.dispose(); direct.dispose(); twice.dispose(); }
});

test('runInto rechecks rank, every extent and stride, backing bytes and overlap before writing', () => {
  const p = sdk.pipeline(), x = p.input();
  const cast = p.compile(p.float32(x)), edge = p.compile(p.scharr(x));
  const pointwise = p.compile(p.clamp(p.add(p.scale(x, 1 / 128), -0.25)));
  const widened = p.compile(p.float64(p.clamp(p.add(p.scale(p.float32(x), 1 / 128), -0.25))));
  p.dispose();
  try {
    for (const shape of layouts) {
      const img = bytes(shape), out = sdk.allocHeapArray(shape, 'float32');
      try {
        const view = out.data;
        assert.equal(cast.runInto(out, img), out);
        assert.deepEqual(view, Float32Array.from(img.data));
        const expected = Float32Array.from(img.data, v => Math.max(0, Math.min(1, v / 128 - 0.25)));
        assert.equal(pointwise.runInto(out, out), out);
        assert.deepEqual(view, expected);
        assert.deepEqual(widened.run(img), new NDArray(Float64Array.from(expected), shape, 'float64'));
        assert.throws(() => edge.runInto(out, out), /alias|overlap|in.place|pointwise/i);
        const partial = new Uint8Array(view.buffer, view.byteOffset + 1, img.size);
        assert.throws(() => cast.runInto(out, shape.length === 1 ? partial : new NDArray(partial, shape, 'uint8')),
          /overlap|alias/i);
        for (let i = 0; i < shape.length; ++i) {
          ++img.strides[i];
          assert.throws(() => cast.runInto(out, img), /contiguous/i);
          --img.strides[i];
          ++out.strides[i];
          assert.throws(() => cast.runInto(out, img), /contiguous|layout/i);
          --out.strides[i];
        }
        ++out.shape[0];
        assert.throws(() => cast.runInto(out, img), /allocation|shape/i);
        --out.shape[0];
        assert.deepEqual(view, expected);
        assert.equal(edge.runInto(out, out.toNDArray()), out);
        close(out.toNDArray(), shape, gradient(Float64Array.from(expected), shape, smooth[2]), 'float32');
      } finally { out.dispose(); }
    }
    const img = bytes([3, 4, 5]);
    for (const other of [[4, 3, 5], [12, 5], [1, 3, 4, 5]]) {
      const wrong = sdk.allocHeapArray(other, 'float32');
      try {
        wrong.data.fill(37);
        assert.throws(() => cast.runInto(wrong, img), /shape/i);
        assert.deepEqual(wrong.data, new Float32Array(img.size).fill(37));
      } finally { wrong.dispose(); }
    }
    const changing = img.copy(), original = changing.data;
    Object.defineProperty(changing, 'data', { get() {
      changing.shape[0] = 4;
      changing.shape[1] = 3;
      return original;
    } });
    assert.deepEqual(cast.run(changing), img.astype('float32'));
    for (const invalid of [[], [1, 2, 1, 1, 3], [2, 0, 4]]) {
      assert.throws(() => cast.run(bytes(invalid)), /shape|nonempty/i);
    }
  } finally { cast.dispose(); edge.dispose(); pointwise.dispose(); widened.dispose(); }
});

test('runInto preserves rounded pointwise comparisons, packed tails and in-place clamp bits', () => {
  const p = sdk.pipeline(), x = p.input();
  const score = p.invert(p.clamp(p.add(p.scale(x, 1.25), -0.125)));
  const mask = p.compile(p.invert(p.greater(score, 0.5)));
  const precise = p.compile(p.greater(p.add(x, -(1 + 2 ** -30)), -(2 ** -31)));
  const clamp = p.compile(p.clamp(x));
  p.dispose();
  const shape = [3, 7], out = sdk.allocHeapArray(shape, 'bool');
  try {
    for (const dtype of ['float32', 'float64']) {
      const input = sdk.allocHeapArray(shape, dtype);
      try {
        const data = input.data, round = dtype === 'float32' ? Math.fround : Number;
        data.set([-Infinity, -0, 0, 0.5 - 2 ** -25, 0.5, 0.5 + 2 ** -24, 1, Infinity, NaN,
          0.75, -8, 1.25, 0.125, 3, 0.375, 0.5, NaN, 0.125, -0, 1, 1.125]);
        const expected = Uint8Array.from(data, v => {
          const t = round(round(v * 1.25) - 0.125);
          return !(round(1 - (t < 0 ? 0 : t > 1 ? 1 : t)) > 0.5);
        });
        assert.equal(mask.runInto(out, input), out);
        assert.deepEqual(out.data, expected);
        precise.runInto(out, input);
        assert.deepEqual(out.data, Uint8Array.from(data, v => round(v - (1 + 2 ** -30)) > -(2 ** -31)));
        if (dtype === 'float32') {
          const bits = new Uint32Array(data.buffer, data.byteOffset, data.length);
          bits[8] = 0x7f800123;
          bits[16] = 0xffc23456;
          clamp.runInto(input, input);
          assert.deepEqual([bits[1], bits[8], bits[16], bits[18]], [0x80000000, 0x7f800123, 0xffc23456, 0x80000000]);
        }
      } finally { input.dispose(); }
    }
  } finally { out.dispose(); mask.dispose(); precise.dispose(); clamp.dispose(); }
});

test('heap Gaussian keeps tap order and float32 pass rounding at strip edges and short tails', () => {
  const shape = [15, 257], input = sdk.allocHeapArray(shape, 'float32'), out = sdk.allocHeapArray(shape, 'float32');
  try {
    for (const [mode, sigma, truncate] of [['nearest', 1, 4], ['reflect', 1.1, 2.5]]) {
      const p = sdk.pipeline(), plan = p.compile(p.gaussian(p.input(), sigma, mode, truncate));
      p.dispose();
      try {
        const data = input.data;
        for (let i = 0; i < data.length; ++i) data[i] = ((i * 113) % 311) / 64;
        // A folded symmetric sum would retain the small center contribution.
        for (let y = 0; y < shape[0]; ++y) data.set([2 ** 70, 1, -(2 ** 70)], y * shape[1] + 19);
        const expected = gaussian(data, shape, mode, sigma, truncate);
        assert.equal(plan.runInto(out, input), out);
        assert.deepEqual(out.data, expected);
        assert.throws(() => plan.runInto(input, input), /alias|overlap|in.place|pointwise/i);
        data[data.length - 1] = NaN;
        plan.runInto(out, input);
        assert.ok(Number.isNaN(out.data.at(-1)));
        assert.equal(out.data[0], expected[0]);
      } finally { plan.dispose(); }
    }
  } finally { input.dispose(); out.dispose(); }
});

test('precise Gaussian matches scalar strips across SIMD windows, seams and incomplete row groups', () => {
  for (const [h, w, sigma, mode] of [
    [5, 66, 0.5, 'nearest'], [18, 515, 1, 'reflect'], [19, 271, 2, 'nearest'], [35, 259, 4, 'reflect'],
  ]) {
    const p = sdk.pipeline(), plan = p.compile(p.gaussian(p.input(), sigma, mode, 4, 'precise'));
    p.dispose();
    try {
      const image = NDArray.zeros([h, w], 'float32'), data = image.data;
      for (let i = 0; i < data.length; ++i) data[i] = ((i * 197) % 541 - 270) / 71;
      // The small middle row must disappear between the two large terms,
      // including when these columns straddle a horizontal strip boundary.
      const mid = Math.floor(h / 2) * w + Math.min(252, w - 12);
      data.fill(2 ** 70, mid - w, mid - w + 12);
      data.fill(1, mid, mid + 12);
      data.fill(-(2 ** 70), mid + w, mid + w + 12);
      const actual = plan.run(image).data;
      // Keep real neighbors on both sides, but stay below the SIMD width
      // cutoff even at radius 16. The scalar SDK uses identical kernel bits.
      const radius = 4 * sigma;
      for (let x = 0; x < w; x += 31) {
        const stop = Math.min(x + 31, w), left = Math.max(0, x - radius);
        const width = Math.min(w, stop + radius) - left;
        const strip = NDArray.zeros([h, width], 'float32');
        for (let y = 0; y < h; ++y)
          strip.data.set(data.subarray(y * w + left, y * w + left + width), y * width);
        const expected = plan.run(strip).data;
        for (let y = 0; y < h; ++y) {
          const offset = y * width - left;
          assert.deepEqual(actual.subarray(y * w + x, y * w + stop), expected.subarray(offset + x, offset + stop),
            `${mode} sigma=${sigma} at row ${y}, columns ${x}..${stop - 1}`);
        }
      }
    } finally { plan.dispose(); }
  }
});

test('catalog profiles distinguish equal-volume layouts and recheck vector arguments and paired arrays', () => {
  const p = sdk.pipeline(), x = p.input(), y = p.input(), sigma = p.input(), target = p.input(), scales = p.input();
  const plan = p.compile(p.call(sdk.metrics.mean_squared_error, x, y), p.call(sdk.filters.gaussian, x, { sigma }),
    p.call(sdk.filters.sobel, x), p.call(sdk.transform.resize, x, target, { order: 0 }),
    p.call(sdk.transform.rescale, x, scales, { order: 0 }), p.call(sdk.transform.downscale_local_mean, x, 2));
  p.dispose();
  const line = path => plan.explain().split('\n').find(line => line.includes(`catalog "${path}"`));
  try {
    for (const shape of layouts) {
      const img = bytes(shape), other = img.copy();
      other.data[0] = 12;
      const sigma = shape.map((_, i) => i % 2 ? 0 : 0.75), target = shape.map(n => n + 1);
      const scales = shape.map((_, i) => i % 2 ? 1 : 1.25);
      assert.deepEqual(plan.run(img, other, sigma, target, scales), [sdk.metrics.mean_squared_error(img, other),
        sdk.filters.gaussian(img, { sigma }), sdk.filters.sobel(img), sdk.transform.resize(img, target, { order: 0 }),
        sdk.transform.rescale(img, scales, { order: 0 }), sdk.transform.downscale_local_mean(img, 2)]);
    }
    for (const path of ['metrics.mean_squared_error', 'filters.gaussian', 'filters.sobel', 'transform.resize',
      'transform.rescale', 'transform.downscale_local_mean']) {
      assert.match(line(path), new RegExp(`dispatch=adaptive.*profiles=${layouts.length}\\b`));
    }
    const img = bytes([3, 4, 5]);
    assert.throws(() => plan.run(img, img.reshape(4, 3, 5), [1, 1, 1], [3, 4, 5], [1, 1, 1]), /same dimensions/i);
    assert.match(line('metrics.mean_squared_error'), /dispatch=ordered/);
    assert.throws(() => plan.run(img, img, [1, 1], [3, 4, 5], [1, 1, 1]), /sigma length/i);
    assert.match(line('filters.gaussian'), /dispatch=ordered/);
    let reads = 0;
    const dynamic = [1, 0, 1];
    Object.defineProperty(dynamic, 1, { get() { ++reads; return 0.5; } });
    const result = plan.run(img, img, dynamic, [3, 4, 5], [1, 1, 1]);
    assert.deepEqual(result[1], sdk.filters.gaussian(img, [1, 0.5, 1]));
    assert.equal(reads, 1);
    assert.match(line('filters.gaussian'), /dispatch=ordered/);
  } finally { plan.dispose(); }
});

test('catalog preserves full RGB, footprint, mask and block ranks without absorbing output effects', () => {
  const p = sdk.pipeline(), x = p.input(), rgb = p.input(), fp = p.input(), options = p.input(), block = p.input();
  const plan = p.compile(p.call(sdk.color.rgb2gray, rgb), p.call(sdk.filters.rank.mean, x, fp, options),
    p.call(sdk.measure.block_reduce, x, block));
  p.dispose();
  const line = path => plan.explain().split('\n').find(line => line.includes(`catalog "${path}"`));
  try {
    for (const shape of [[7], [3, 4, 5], [2, 3, 4, 1]]) {
      const input = bytes(shape), rgb = bytes([...shape, 3]), footprint = NDArray.ones(shape.map(() => 3), 'bool');
      const mask = NDArray.ones(shape, 'bool'), block = shape.map((_, i) => i % 2 ? 1 : 2);
      mask.data[1] = 0;
      const expected = sdk.filters.rank.mean(input, footprint, { mask });
      assert.deepEqual(plan.run(input, rgb, footprint, { mask }, block), [sdk.color.rgb2gray(rgb),
        expected, sdk.measure.block_reduce(input, block)]);
      for (const path of ['color.rgb2gray', 'filters.rank.mean', 'measure.block_reduce']) {
        assert.match(line(path), /dispatch=adaptive/);
      }
      const out = NDArray.zeros(shape, 'uint8');
      assert.equal(plan.run(input, rgb, footprint, { mask, out }, block)[1], out);
      assert.deepEqual(out, expected);
      assert.match(line('filters.rank.mean'), /dispatch=ordered/);
    }
  } finally { plan.dispose(); }
});

test('changing worker limits and spatial rank does not change stencil results', () => {
  const p = sdk.pipeline(), x = p.input();
  const plan = p.compile(p.prewitt(p.gaussian(x, 0.8, 'reflect', 3)));
  p.dispose();
  try {
    for (const shape of [[67584], [16, 44, 96], [4, 4, 44, 96]]) {
      const img = bytes(shape);
      sdk.setNumThreads(1);
      const serial = plan.run(img);
      sdk.setNumThreads(2);
      assert.deepEqual(plan.run(img), serial);
      assert.deepEqual(serial.shape, shape);
      assert.equal(sdk.getNumThreads(), 2);
    }
  } finally { sdk.setNumThreads(2); plan.dispose(); }
});
