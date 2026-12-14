import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV({ numThreads: 2 }); });
after(async () => { await sdk?.destroy(); });

test('native scheduling preserves effects, nested references, aliases and real SDK pure calls', () => {
  const p = sdk.pipeline();
  const image = p.input();
  const power = p.input();
  const effects = [];
  p.call(v => effects.push(v), power);
  p.pure(() => { throw new Error('unused pure operation'); }, image);
  const corrected = p.pure(sdk.exposure.adjust_gamma, image, { gamma: power, gain: 0.75 });
  const options = { images: [corrected, image], power };
  options.self = options;
  const result = p.call((a, b) => {
    assert.equal(a, b);
    assert.equal(a.self, a);
    effects.push(a.power + 10);
    return a.images;
  }, options, options);
  p.call(() => effects.push('done'));
  const plan = p.compile(result, corrected, corrected);
  p.dispose();
  p.dispose();
  try {
    assert.throws(() => p.input(), /disposed/i);
    const input = sdk.asNDArray([[0, 0.1], [0.5, 1]]);
    for (const gamma of [2, 1]) {
      const [pair, first, second] = plan.run(input, gamma);
      assert.equal(pair[0], first);
      assert.equal(pair[1], input);
      assert.equal(first, second);
      assert.deepEqual(first, sdk.exposure.adjust_gamma(input, { gamma, gain: 0.75 }));
    }
    assert.deepEqual(effects, [2, 12, 'done', 1, 11, 'done']);
    assert.equal(options.images[0], corrected);
    assert.match(plan.explain(), /pure/i);
  } finally {
    plan.dispose();
    plan.dispose();
  }
  assert.throws(() => plan.run(), /disposed/i);
  assert.throws(() => plan.explain(), /disposed/i);
});

function catalogLine(plan, path) {
  const details = plan.explain();
  const line = details.split('\n').find(line => line.includes(`catalog "${path}"`));
  assert.ok(line, `Missing ${path} in ${details}`);
  return line;
}

test('ordinary SDK calls adapt by dtype and shape without profiling ordered fallbacks', () => {
  const p = sdk.pipeline();
  const image = p.input();
  const plan = p.compile(p.call(sdk.filters.prewitt, image), p.call(sdk.morphology.erosion, image));
  p.dispose();
  const gray = sdk.asNDArray([[0, 1, 3], [6, 9, 2], [4, 5, 7]], undefined, 'uint8');
  const heap = sdk.toHeapArray(gray);
  try {
    assert.match(catalogLine(plan, 'filters.prewitt'), /eligible=yes dispatch=pending/);
    function compare(input, edgeRoute, erosionRoute) {
      const expected = [sdk.filters.prewitt(input), sdk.morphology.erosion(input)];
      assert.deepEqual(plan.run(input), expected);
      assert.ok(catalogLine(plan, 'filters.prewitt').includes(`dispatch=${edgeRoute}`));
      assert.ok(catalogLine(plan, 'morphology.erosion').includes(`dispatch=${erosionRoute}`));
    }
    compare(gray, 'adaptive', 'adaptive');
    compare(gray.astype('float32'), 'adaptive', 'ordered');
    compare(NDArray.ones([4, 5], 'uint8'), 'adaptive', 'adaptive');
    assert.match(catalogLine(plan, 'filters.prewitt'), /profiles=3\b/);
    assert.match(catalogLine(plan, 'morphology.erosion'), /profiles=2\b/);
    const profiles = () => plan.explain().split('\n').filter(line => line.includes('samples='));
    const learned = profiles();
    class Derived extends NDArray {}
    const badStride = gray.copy();
    badStride.strides[0]++;
    for (const input of [
      new Derived(gray.data, gray.shape, gray.dtype),
      new NDArray(new Uint8Array(10).subarray(1), gray.shape, gray.dtype),
      new NDArray(new Uint8Array(new SharedArrayBuffer(9)), gray.shape, gray.dtype),
      badStride, heap, [[1, 2], [3, 4]],
    ]) compare(input, 'ordered', 'ordered');
    assert.deepEqual(profiles(), learned);
    gray.data[1] = 33;
    compare(gray, 'adaptive', 'adaptive');
  } finally {
    heap.dispose();
    plan.dispose();
  }
});

test('an ordinary rgb2gray call actually alternates pthread and serial worker budgets', () => {
  const p = sdk.pipeline();
  const plan = p.compile(p.call(sdk.color.rgb2gray, p.input()));
  p.dispose();
  try {
    const image = NDArray.ones([512, 512, 3], 'uint8');
    image.data[0] = 250;
    const expected = sdk.color.rgb2gray(image);
    const before = sdk.parallelDispatchCount();
    assert.deepEqual(plan.run(image), expected);
    const first = sdk.parallelDispatchCount();
    assert.deepEqual(plan.run(image), expected);
    assert.notEqual(first > before, sdk.parallelDispatchCount() > first);
    assert.equal(sdk.getNumThreads(), 2);
    assert.match(catalogLine(plan, 'color.rgb2gray'), /dispatch=adaptive/);
    assert.match(plan.explain(), /worker_budget .*\[2 samples=1\b.*\[1 samples=1\b/);
    const unsupported = NDArray.ones([2, 3, 3], 'float32');
    assert.deepEqual(plan.run(unsupported), sdk.color.rgb2gray(unsupported));
    assert.match(catalogLine(plan, 'color.rgb2gray'), /dispatch=ordered/);
  } finally { plan.dispose(); }
});

test('a short byte sum starts serially but still tries the two-worker budget', () => {
  const p = sdk.pipeline();
  const plan = p.compile(p.call(sdk.filters.threshold_mean, p.input()));
  p.dispose();
  try {
    const image = NDArray.ones([3, 257, 513], 'uint8');
    const n = image.data.length;
    image.data[n - 1] = 0;
    const before = sdk.parallelDispatchCount();
    assert.equal(plan.run(image), (n - 1) / n);
    assert.equal(sdk.parallelDispatchCount(), before);
    // Worker budgets now get consecutive warm calls. Exercise both teams
    // within the exploration window without pinning the switch to call two.
    for (let i = 1; i < 16 && sdk.parallelDispatchCount() === before; ++i) {
      image.data[n - 1] = i % 2;
      assert.equal(plan.run(image), (n - 1 + i % 2) / n);
    }
    assert.ok(sdk.parallelDispatchCount() > before);
    assert.equal(sdk.getNumThreads(), 2);
  } finally { plan.dispose(); }
});

test('pair and mask guards recheck both inputs, preserving eager errors and reuse', () => {
  const p = sdk.pipeline();
  const a = p.input(), b = p.input(), mask = p.input();
  const plan = p.compile(p.call(sdk.metrics.mean_squared_error, a, b), p.call(sdk.morphology.remove_small_objects, mask));
  p.dispose();
  try {
    const left = NDArray.ones([3, 4], 'uint8');
    const right = NDArray.zeros([3, 4], 'uint8');
    const binary = NDArray.ones([3, 4], 'bool');
    const check = (other, objects, route) => {
      assert.deepEqual(plan.run(left, other, objects), [
        sdk.metrics.mean_squared_error(left, other), sdk.morphology.remove_small_objects(objects),
      ]);
      assert.ok(catalogLine(plan, 'metrics.mean_squared_error').includes(`dispatch=${route}`));
      assert.ok(catalogLine(plan, 'morphology.remove_small_objects').includes(`dispatch=${route}`));
    };
    check(right, binary, 'adaptive');
    check(right.astype('float64'), binary.astype('uint8'), 'ordered');
    assert.throws(() => plan.run(left, right.reshape(4, 3), binary), /same dimensions/i);
    assert.match(catalogLine(plan, 'metrics.mean_squared_error'), /dispatch=ordered/);
    check(right, binary, 'adaptive');
  } finally { plan.dispose(); }
});

test('out arguments, unused mutations, nested inputs and rank aliases retain eager semantics', () => {
  const p = sdk.pipeline();
  const x = p.input(), out = p.input(), row = p.input(), mask = p.input();
  const eroded = p.call(sdk.morphology.erosion, x, null, out);
  p.call(sdk.draw.set_color, out, [[0], [0]], 99);
  const median = p.call(sdk.filters.rank.generic.median, out);
  const edge = p.call(sdk.filters.prewitt, [row]);
  const masked = p.call(sdk.filters.sobel, x, mask);
  const plan = p.compile(eroded, median, edge, masked);
  p.dispose();
  try {
    const image = sdk.asNDArray([[7, 8, 9], [3, 5, 1], [2, 4, 6]], undefined, 'uint8');
    const target = NDArray.zeros(image.shape, 'uint8');
    const expected = sdk.morphology.erosion(image);
    expected.data[0] = 99;
    const [written, filtered, gradient, sobel] = plan.run(image, target, [1, 2, 4], null);
    assert.equal(written, target);
    assert.deepEqual(target, expected);
    assert.deepEqual(filtered, sdk.filters.rank.median(expected));
    assert.deepEqual(gradient, sdk.filters.prewitt([[1, 2, 4]]));
    assert.deepEqual(sobel, sdk.filters.sobel(image, null));
    for (const path of ['morphology.erosion', 'draw.set_color', 'filters.prewitt', 'filters.sobel']) {
      assert.match(catalogLine(plan, path), /eligible=no dispatch=ordered/);
    }
    assert.match(catalogLine(plan, 'filters.rank.median'), /eligible=yes dispatch=adaptive/);
  } finally { plan.dispose(); }
});

test('replacing an SDK method cannot promote a stateful callback or trigger name getters', () => {
  const original = sdk.filters.prewitt;
  const events = [];
  const spoof = value => { events.push(value.data[0]++); };
  Object.defineProperty(spoof, 'name', { value: 'filters.prewitt' });
  const observer = value => events.push(value.data[0]);
  Object.defineProperty(observer, 'name', { get() { throw new Error('unexpected name lookup'); } });
  sdk.filters.prewitt = spoof;
  try {
    const p = sdk.pipeline();
    const x = p.input();
    p.call(sdk.filters.prewitt, x);
    const edges = p.call(original, x);
    p.call(observer, x);
    const plan = p.compile(edges);
    p.dispose();
    try {
      const input = NDArray.zeros([3, 4], 'uint8');
      for (let i = 0; i < 2; ++i) assert.deepEqual(plan.run(input), original(input));
      assert.deepEqual(events, [0, 1, 1, 2]);
      assert.equal(plan.explain().match(/catalog /g)?.length, 1);
      assert.match(catalogLine(plan, 'filters.prewitt'), /dispatch=adaptive/);
    } finally { plan.dispose(); }
  } finally { sdk.filters.prewitt = original; }
});

test('runtime eligibility does not probe getters or proxy traps beyond the eager call', () => {
  const p = sdk.pipeline();
  const plan = p.compile(p.call(sdk.filters.prewitt, p.input()));
  p.dispose();
  try {
    const seen = [];
    const input = NDArray.ones([3, 4], 'uint8');
    const proxy = new Proxy(input, {
      getPrototypeOf(target) { seen.push('prototype'); return Reflect.getPrototypeOf(target); },
      getOwnPropertyDescriptor() { throw new Error('unexpected descriptor lookup'); },
    });
    const custom = input.copy();
    const data = custom.data;
    Object.defineProperty(custom, 'data', { get() { seen.push('data'); return data; } });
    const layout = input.copy();
    layout.strides = new Proxy(layout.strides, { get() { throw new Error('unexpected stride lookup'); } });
    for (const value of [proxy, custom, layout]) {
      const expected = sdk.filters.prewitt(value);
      const eager = seen.splice(0);
      assert.deepEqual(plan.run(value), expected);
      assert.deepEqual(seen.splice(0), eager);
      assert.match(catalogLine(plan, 'filters.prewitt'), /dispatch=ordered/);
    }
    assert.throws(() => plan.run(null), /Unsupported input/);
    assert.deepEqual(plan.run(input), sdk.filters.prewitt(input));
    assert.match(catalogLine(plan, 'filters.prewitt'), /dispatch=adaptive/);
  } finally { plan.dispose(); }
});

test('arbitrary graph classes, method receivers and multi-value returns work through callbacks', () => {
  const p = sdk.pipeline();
  const costs = p.input();
  const mcp = p.call(x => new sdk.graph.MCP(x, { fully_connected: false }), costs);
  const solve = p.call(m => m.find_costs([[0, 0]]), mcp);
  const path = p.call(m => m.traceback([1, 2]), mcp);
  const plan = p.compile(solve, path);
  p.dispose();
  try {
    const data = sdk.asNDArray([[1, 1, 1], [9, 9, 1]]);
    const eager = new sdk.graph.MCP(data, { fully_connected: false });
    const [solution, route] = plan.run(data);
    assert.deepEqual(solution, eager.find_costs([[0, 0]]));
    assert.deepEqual(route, eager.traceback([1, 2]));
  } finally { plan.dispose(); }
});

test('variants invoke just one equivalent function per run on changing inputs', () => {
  const p = sdk.pipeline();
  const x = p.input();
  let calls = 0;
  const y = p.variants([
    a => { ++calls; return sdk.util.invert(a); },
    a => { ++calls; return sdk.util.invert(a, false); },
  ], x);
  const plan = p.compile(y);
  p.dispose();
  try {
    for (const input of [sdk.asNDArray([[0.1, 0.5]]), sdk.asNDArray([[1], [2], [3]], undefined, 'uint8')]) {
      for (let i = 0; i < 5; ++i) {
        const count = calls;
        assert.deepEqual(plan.run(input), sdk.util.invert(input));
        assert.equal(calls, count + 1);
      }
    }
    assert.match(plan.explain(), /variants/i);
  } finally { plan.dispose(); }
});

test('fused native image operations handle dynamic HW/HWC, options, and boolean results', () => {
  const p = sdk.pipeline();
  const rgb = p.input();
  const gray = p.rgb2gray(rgb);
  const smooth = p.gaussian(gray, 0.8, 'reflect', 3);
  const edge = p.sobel(smooth);
  const mask = p.greater(edge, 0.05);
  const fused = p.compile(mask);
  const split = p.compile(gray, smooth, edge, mask);
  p.dispose();
  try {
    for (const [h, w] of [[5, 9], [7, 13]]) {
      const data = new Uint8Array(h * w * 3);
      for (let i = 0; i < h; ++i) data.fill(255, (i * w + (w >> 1)) * 3, (i + 1) * w * 3);
      const image = new NDArray(data, [h, w, 3], 'uint8');
      const [luma, , , expected] = split.run(image);
      assert.equal(luma.dtype, 'float64');
      assert.ok(Math.abs(luma.data[w - 1] - 1) < 1e-12);
      const got = fused.run(image);
      assert.equal(got.dtype, 'bool');
      assert.deepEqual(got.shape, [h, w]);
      assert.deepEqual(got.data, expected.data);
      assert.equal(got.data[0], 0);
      assert.equal(got.data[w >> 1], 1);
    }
    assert.match(fused.explain(), /chain/i);
    assert.throws(() => fused.run(sdk.asNDArray([[1, 2]])), /rgb|channel/i);
  } finally {
    fused.dispose();
    split.dispose();
  }
});

test('heap inputs survive growth, native outputs own storage, and mutations reach later chains', () => {
  const p = sdk.pipeline();
  const x = p.input();
  const mid = p.invert(x);
  p.call(a => { a.data[0] = 17; }, mid);
  const result = p.invert(mid);
  const plan = p.compile(mid, result, mid);
  p.dispose();
  const heap = sdk.allocHeapArray([2, 2], 'uint8');
  let growth;
  try {
    heap.data.set([10, 20, 30, 40]);
    const [first, returned, duplicate] = plan.run(heap);
    assert.equal(first, duplicate);
    assert.deepEqual(first.data, Uint8Array.of(17, 235, 225, 215));
    assert.deepEqual(returned.data, Uint8Array.of(238, 20, 30, 40));
    assert.notEqual(first.data.buffer, sdk.raw.HEAPU8.buffer);
    const oldSize = sdk.raw.HEAPU8.byteLength;
    growth = sdk.HeapNDArray.alloc(sdk.raw, [oldSize + 65536], 'uint8');
    assert.ok(sdk.raw.HEAPU8.byteLength > oldSize);
    heap.data[1] = 70;
    assert.deepEqual(plan.run(heap)[1].data, Uint8Array.of(238, 70, 30, 40));
    assert.deepEqual(returned.data, Uint8Array.of(238, 20, 30, 40));
    heap.dispose();
    assert.throws(() => plan.run(heap), /disposed/i);
  } finally {
    growth?.dispose();
    heap.dispose();
    plan.dispose();
  }
});

test('image validation and callback failures leave plans reusable', () => {
  const p = sdk.pipeline();
  const other = sdk.pipeline();
  const x = p.input();
  assert.throws(() => other.call(() => 0, { values: [x] }), /pipeline/i);
  assert.throws(() => other.compile(x), /pipeline/i);
  assert.throws(() => p.compile(), /output/i);
  assert.throws(() => p.variants([sdk.util.invert], x), /two/i);
  assert.throws(() => p.variants([sdk.util.invert, ,], x), /function/i);
  assert.throws(() => p.gaussian(x, 1, 'wrap'), /mode/i);
  assert.throws(() => p.greater(x), /number/i);
  other.dispose();
  const y = p.invert(x);
  const sentinel = { failed: true };
  const check = p.call(a => {
    if (a.data[0] === 0) throw sentinel;
    if (a.data[0] === 1) plan.dispose();
    return a;
  }, y);
  const plan = p.compile(check);
  p.dispose();
  try {
    assert.throws(() => plan.run(), /input/i);
    assert.deepEqual(plan.run(sdk.asNDArray([0.5, 2])), sdk.asNDArray([0.5, -1]));
    assert.throws(() => plan.run(NDArray.ones([], 'float64')), /shape/i);
    assert.throws(() => plan.run(new NDArray(Uint8Array.of(1), [1, 1], 'float64')), /dtype/i);
    const malformed = sdk.asNDArray([[1, 2]]);
    malformed.strides[0] = 3;
    assert.throws(() => plan.run(malformed), /contiguous/i);
    assert.throws(() => plan.run(sdk.asNDArray([[1]])), error => error === sentinel);
    assert.throws(() => plan.run(sdk.asNDArray([[0]])), /running/i);
    const data = Float32Array.of(10, 0.25, 0.5, 99).subarray(1, 3);
    const output = plan.run(new NDArray(data, [1, 2], 'float32'));
    assert.equal(output.dtype, 'float32');
    assert.deepEqual(output.data, Float32Array.of(0.75, 0.5));
  } finally { plan.dispose(); }
});

test('SDK destruction disposes remaining builders and plans', async () => {
  const instance = await initSlimCV();
  const builder = instance.pipeline();
  const plan = builder.compile(builder.call(() => 42));
  await instance.destroy();
  assert.throws(() => plan.run(), /disposed/i);
  assert.throws(() => builder.input(), /disposed/i);
  assert.throws(() => instance.pipeline(), /destroyed/i);
  plan.dispose();
  builder.dispose();
});
