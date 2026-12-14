import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV({ numThreads: 2 }); });
after(async () => { await sdk?.destroy(); });

function gray() {
  return new NDArray(Uint8Array.of(0, 16, 255, 2, 41, 37, 109, 86, 51, 12, 7, 126), [3, 4], 'uint8');
}

function dispatch(plan, path, expected) {
  const line = plan.explain().split('\n').find(s => s.includes(`catalog "${path}"`));
  assert.ok(line?.includes(`dispatch=${expected}`), line ?? plan.explain());
  return line;
}

test('constants retain primitive values after the builder is disposed, not mutable references', () => {
  const p = sdk.pipeline();
  const literals = [null, undefined, true, -0, NaN, 12n, 'text', Symbol('token')];
  const refs = literals.map(value => p.constant(value));
  for (const value of [{}, Object.freeze([]), gray(), () => 1, refs[0]]) {
    assert.throws(() => p.constant(value), /immutable primitive/i);
  }
  const plan = p.compile(...refs, p.call((x, n) => x + n, p.input(), p.constant(3)));
  p.dispose();
  try {
    assert.deepEqual(plan.run(4), [...literals, 7]);
    assert.deepEqual(plan.run(-2), [...literals, 1]);
  } finally { plan.dispose(); }
});

test('raw casts, arithmetic rounding, clamp and output ownership survive repeated calls', () => {
  const p = sdk.pipeline();
  const x = p.input();
  assert.throws(() => p.add(x, p.constant(2)), /number/i);
  assert.throws(() => p.scale(x), /number/i);
  const narrow = p.float32(x);
  const f = p.float64(p.clamp(p.add(p.scale(narrow, 0.3), -0.1)));
  const plan = p.compile(f);
  const cast = p.compile(p.float32(narrow));
  const scale = p.compile(p.scale(x, 2));
  p.dispose();
  try {
    const values = Float64Array.of(-Infinity, NaN, 0, 0.7, 1.1, 1.3, 2.9, Infinity);
    const img = new NDArray(values, [2, 4], 'float64');
    const expected = Float64Array.from(values, v => Math.min(1, Math.max(0,
      Math.fround(Math.fround(Math.fround(v) * 0.3) - 0.1))));
    const saved = plan.run(img);
    assert.equal(saved.dtype, 'float64');
    assert.deepEqual(Array.from(saved.data), Array.from(expected));
    const bytes = gray();
    assert.deepEqual(cast.run(bytes), bytes.astype('float32'));
    const alreadyNarrow = bytes.astype('float32');
    const copy = cast.run(alreadyNarrow);
    copy.data[0] = 77;
    assert.equal(alreadyNarrow.data[0], 0);
    assert.throws(() => scale.run(bytes), /float|dtype/i);
    const volume = bytes.reshape(3, 4, 1);
    assert.deepEqual(cast.run(volume), volume.astype('float32'));
    assert.throws(() => cast.run(bytes.reshape(3, 4, 1, 1, 1)), /shape/i);
    values.fill(20);
    assert.deepEqual(plan.run(img).data, new Float64Array(8).fill(1));
    assert.deepEqual(Array.from(saved.data), Array.from(expected));
  } finally { plan.dispose(); cast.dispose(); scale.dispose(); }
});

test('branch execution preserves source mapping, individual ownership and duplicate output identity', () => {
  const p = sdk.pipeline();
  const a = p.input(), b = p.input();
  const pre = p.prewitt(a), scharr = p.scharr(a), right = p.invert(b);
  const plan = p.compile(right, pre, scharr, pre, p.prewitt(a));
  p.dispose();
  const heap = sdk.toHeapArray(gray());
  try {
    const other = gray().astype('float32');
    const [inverted, first, second, duplicate, distinct] = plan.run(heap, other);
    assert.deepEqual(inverted, sdk.util.invert(other));
    assert.equal(first, duplicate);
    assert.notEqual(first, distinct);
    for (const [actual, expected] of [[first, sdk.filters.prewitt(gray())], [second, sdk.filters.scharr(gray())]]) {
      assert.equal(actual.dtype, expected.dtype);
      assert.deepEqual(actual.shape, expected.shape);
      for (let i = 0; i < actual.size; ++i) assert.ok(Math.abs(actual.data[i] - expected.data[i]) < 1e-12);
    }
    const original = first.data.slice();
    first.data.fill(19);
    heap.data.fill(0);
    assert.deepEqual(plan.run(heap, other)[1].data, new Float64Array(12));
    assert.deepEqual(distinct.data, original);
  } finally { heap.dispose(); plan.dispose(); }
});

test('an observable input conversion is not speculatively invoked or shared between branches', () => {
  const p = sdk.pipeline();
  const x = p.input();
  const plan = p.compile(p.invert(x), p.greater(x, 1));
  p.dispose();
  try {
    const input = NDArray.zeros([1, 1], 'uint8');
    let reads = 0;
    Object.defineProperty(input, 'data', { get() { return Uint8Array.of(++reads); } });
    const [neg, mask] = plan.run(input);
    assert.equal(neg.data[0], 254);
    assert.equal(mask.data[0], 1);
    assert.equal(reads, 2);
  } finally { plan.dispose(); }
});

test('runInto writes an existing heap view, supports exact pointwise aliases and preserves ordinary results', () => {
  const p = sdk.pipeline();
  const x = p.input();
  const toFloat = p.compile(p.float32(x));
  const pointwise = p.compile(p.clamp(p.add(p.scale(x, 1 / 255), 0.25)));
  const edge = p.compile(p.prewitt(x));
  p.dispose();
  const image = gray(), source = sdk.toHeapArray(image), out = sdk.allocHeapArray(image.shape, 'float32');
  try {
    const view = out.data;
    const saved = toFloat.run(source);
    assert.equal(toFloat.runInto(out, source), out);
    assert.deepEqual(view, Float32Array.from(image.data));
    const expected = pointwise.run(out);
    assert.equal(pointwise.runInto(out, out), out);
    assert.deepEqual(view, expected.data);
    assert.deepEqual(saved, image.astype('float32'));
    assert.throws(() => edge.runInto(out, out), /alias|overlap|in.place|pointwise/i);
    const overlap = new NDArray(new Uint8Array(view.buffer, view.byteOffset + 1, image.size), image.shape, 'uint8');
    assert.throws(() => toFloat.runInto(out, overlap), /overlap|alias/i);
    assert.deepEqual(view, expected.data);
    const oldSize = sdk.raw.HEAPU8.byteLength;
    const growth = sdk.HeapNDArray.alloc(sdk.raw, [oldSize + 65536], 'uint8');
    try {
      assert.ok(sdk.raw.HEAPU8.byteLength > oldSize);
      image.data[0] = 9;
      assert.equal(toFloat.runInto(out, image), out);
      assert.deepEqual(view, Float32Array.from(image.data));
      assert.equal(source.data[0], 0);
    } finally { growth.dispose(); }
  } finally {
    toFloat.dispose(); pointwise.dispose(); edge.dispose(); source.dispose(); out.dispose();
  }
});

test('runInto cannot skip effects, accept duplicate outputs, or execute a callback as a transform', () => {
  const p = sdk.pipeline();
  const x = p.input(), neg = p.invert(x);
  const pair = p.compile(neg, neg);
  let effects = 0;
  const call = p.call(value => { ++effects; return value; }, x);
  const withEffect = p.compile(neg), callbackOnly = p.compile(call);
  p.dispose();
  const out = sdk.allocHeapArray([3, 4], 'uint8');
  try {
    for (const plan of [pair, withEffect, callbackOnly]) {
      assert.throws(() => plan.runInto(out, gray()), /single image chain/i);
    }
    assert.equal(effects, 0);
    assert.deepEqual(out.data, new Uint8Array(12));
    assert.deepEqual(withEffect.run(gray()), sdk.util.invert(gray()));
    assert.equal(effects, 1);
  } finally { pair.dispose(); withEffect.dispose(); callbackOnly.dispose(); out.dispose(); }
});

test('runInto validates live owned storage after input conversion, including reentrant changes', () => {
  const p = sdk.pipeline();
  const plan = p.compile(p.invert(p.input()));
  p.dispose();
  const input = gray(), out = sdk.allocHeapArray(input.shape, 'uint8');
  const badShape = sdk.allocHeapArray([4, 3], 'uint8'), badType = sdk.allocHeapArray(input.shape, 'bool');
  const borrowed = new sdk.HeapNDArray(sdk.raw, 0, out.ptr, out.shape, out.dtype, false);
  try {
    assert.throws(() => plan.runInto(out), /input/i);
    assert.throws(() => plan.runInto(out, input, input), /input/i);
    for (const invalid of [input, borrowed, badShape, badType]) {
      assert.throws(() => plan.runInto(invalid, input), /HeapNDArray|shape|dtype/i);
    }
    const ptr = out.ptr;
    out.ptr = badShape.ptr;
    assert.throws(() => plan.runInto(out, input), /allocation|layout/i);
    assert.deepEqual(badShape.data, new Uint8Array(12));
    out.ptr = ptr;
    const changing = gray();
    const onRead = fn => Object.defineProperty(changing, 'data', {
      configurable: true, get() { fn(); return input.data; },
    });
    onRead(() => { ++out.strides[0]; });
    assert.throws(() => plan.runInto(out, changing), /contiguous|layout/i);
    assert.deepEqual(out.data, new Uint8Array(12));
    --out.strides[0];
    onRead(() => plan.dispose());
    assert.throws(() => plan.runInto(out, changing), /running/i);
    onRead(() => plan.run(input));
    assert.throws(() => plan.runInto(out, changing), /running/i);
    assert.equal(plan.runInto(out, input), out);
    assert.deepEqual(out.toNDArray(), sdk.util.invert(input));
    onRead(() => out.dispose());
    assert.throws(() => plan.runInto(out, changing), /disposed/i);
    assert.throws(() => plan.runInto(out, input), /disposed/i);
    assert.deepEqual(plan.run(input), sdk.util.invert(input));
  } finally { plan.dispose(); out.dispose(); borrowed.dispose(); badShape.dispose(); badType.dispose(); }
});

test('shared guards include footprint, scalar and shape arguments and recheck each invocation', () => {
  const p = sdk.pipeline();
  const x = p.input(), kernel = p.input(), sigma = p.input(), shape = p.input();
  const plan = p.compile(
    p.call(sdk.filters.rank.generic.mean, x, kernel),
    p.call(sdk.filters.gaussian, x, sigma),
    p.call(sdk.filters.butterworth, x, 0.1),
    p.call(sdk.filters.unsharp_mask, x, 0.75, 1.5),
    p.call(sdk.transform.resize, x, shape),
    p.call(sdk.transform.rotate, x, p.constant(35)),
  );
  p.dispose();
  try {
    const input = gray(), fp = NDArray.ones([3, 3], 'bool');
    const size = [4, 5];
    function compare(s) {
      const expected = [sdk.filters.rank.mean(input, fp), sdk.filters.gaussian(input, s),
        sdk.filters.butterworth(input, 0.1), sdk.filters.unsharp_mask(input, 0.75, 1.5),
        sdk.transform.resize(input, size), sdk.transform.rotate(input, 35)];
      assert.deepEqual(plan.run(input, fp, s, size), expected);
    }
    compare(0.6);
    for (const path of ['filters.rank.mean', 'filters.gaussian', 'filters.butterworth',
      'filters.unsharp_mask', 'transform.resize', 'transform.rotate']) dispatch(plan, path, 'adaptive');
    size[1] = 6;
    compare(1.25);
    assert.match(dispatch(plan, 'transform.resize', 'adaptive'), /profiles=2\b/);
    assert.match(dispatch(plan, 'filters.gaussian', 'adaptive'), /profiles=2\b/);
    fp.strides[0]++;
    let reads = 0;
    compare({ get sigma() { ++reads; return 0.8; } });
    assert.equal(reads, 2); // exactly once each in eager and compiled calls
    dispatch(plan, 'filters.rank.mean', 'ordered');
    dispatch(plan, 'filters.gaussian', 'ordered');
  } finally { plan.dispose(); }
});

test('named SDK options and scalar factories recheck literals without losing output effects', () => {
  const p = sdk.pipeline();
  const x = p.input(), radius = p.input();
  const options = { sigma: 0.75 };
  const plan = p.compile(p.call(sdk.filters.gaussian, x, options),
    p.call(sdk.exposure.adjust_gamma, x, { gamma: p.constant(1.2), gain: 0.8 }),
    p.call(sdk.transform.resize, x, [p.constant(5), 6], { order: p.constant(0) }),
    p.call(sdk.morphology.disk, radius));
  p.dispose();
  try {
    const image = gray();
    assert.deepEqual(plan.run(image, 2), [sdk.filters.gaussian(image, options),
      sdk.exposure.adjust_gamma(image, 1.2, 0.8), sdk.transform.resize(image, [5, 6], { order: 0 }),
      sdk.morphology.disk(2)]);
    for (const path of ['filters.gaussian', 'exposure.adjust_gamma', 'transform.resize', 'morphology.disk']) {
      dispatch(plan, path, 'adaptive');
    }
    options.out = NDArray.zeros(image.shape, 'float64');
    assert.equal(plan.run(image, 3)[0], options.out);
    assert.deepEqual(options.out, sdk.filters.gaussian(image, 0.75));
    dispatch(plan, 'filters.gaussian', 'ordered');
  } finally { plan.dispose(); }
});

test('nondefault rank output is an effect; unsupported calls never train a worker profile', () => {
  const p = sdk.pipeline();
  const x = p.input(), out = p.input(), cutoff = p.input();
  const fp = NDArray.ones([3, 3], 'uint8');
  const written = p.call(sdk.filters.rank.mean, x, fp, out);
  const result = p.call(sdk.filters.butterworth, x, cutoff);
  const plan = p.compile(written, result);
  p.dispose();
  try {
    const image = gray(), target = NDArray.zeros(image.shape, 'uint8');
    assert.throws(() => plan.run(image, target, 0.7), /cutoff_frequency_ratio/i);
    assert.deepEqual(target, sdk.filters.rank.mean(image, fp));
    dispatch(plan, 'filters.rank.mean', 'ordered');
    dispatch(plan, 'filters.butterworth', 'ordered');
    assert.equal(plan.run(image, target, 0.2)[0], target);
    dispatch(plan, 'filters.butterworth', 'adaptive');
  } finally { plan.dispose(); }
});

test('portable tuning snapshots validate before merge and heap targets belong to one SDK', async () => {
  function model(instance) {
    const builder = instance.pipeline();
    const result = builder.compile(builder.call(instance.filters.gaussian, builder.input(), 0.875));
    builder.dispose();
    return result;
  }
  const input = gray(), expected = sdk.filters.gaussian(input, 0.875);
  const training = model(sdk);
  try {
    for (let i = 0; i < 8; ++i) assert.deepEqual(training.run(input), expected);
  } finally { training.dispose(); }
  const other = await initSlimCV({ numThreads: 2 });
  const p = other.pipeline(), plan = p.compile(p.invert(p.input()));
  const out = sdk.allocHeapArray([3, 4], 'uint8');
  try {
    const profile = JSON.parse(sdk.hardwareReport());
    assert.ok(profile.logical_cores >= 1 && profile.bandwidth_gbps > 0);
    const snapshot = sdk.exportTuning();
    other.importTuning(snapshot);
    assert.equal(other.exportTuning(), snapshot);
    assert.match(other.tuningReport(), /persistent=no.*entries=[1-9]/);
    assert.throws(() => other.importTuning(snapshot.slice(0, -1)), /tuning snapshot/i);
    assert.throws(() => other.importTuning({ snapshot }), /string/i);
    assert.equal(other.exportTuning(), snapshot);
    const restored = model(other);
    try {
      assert.deepEqual(restored.run(input), expected);
      assert.match(other.tuningReport(), /hits=[1-9]/);
    } finally { restored.dispose(); }
    assert.throws(() => plan.runInto(out, gray()), /SDK/i);
    assert.deepEqual(out.data, new Uint8Array(12));
  } finally { out.dispose(); await other.destroy(); }
  assert.throws(() => plan.runInto(out, gray()), /disposed/i);
  assert.throws(() => other.exportTuning(), /destroyed/i);
  assert.throws(() => other.hardwareReport(), /destroyed/i);
});
