import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk, m;
before(async () => { sdk = await initSlimCV(); m = sdk.morphology; });
after(async () => { await sdk?.destroy(); });

const i64 = values => BigInt64Array.from(values, BigInt);
const u64 = values => BigUint64Array.from(values, BigInt);
const invert = a => new NDArray(a.data.map(v => 255 - v), a.shape, 'uint8');

test('1D plateau representatives, ordered maxima, and closing with the inverse tree', () => {
  const line = new NDArray(Uint8Array.of(0, 4, 4, 1, 3, 0), [6], 'uint8');
  const [parent, order] = m.max_tree(line);
  assert.equal(parent.dtype, 'int64');
  assert.equal(order.dtype, 'int64');
  assert.deepEqual(parent.data, i64([0, 3, 1, 0, 3, 0]));
  assert.deepEqual(order.data, i64([0, 5, 3, 4, 1, 2]));
  const labels = m.max_tree_local_maxima(line, 1, parent, order);
  assert.equal(labels.dtype, 'uint64');
  assert.deepEqual(labels.data, u64([0, 1, 1, 0, 2, 0]));
  const expected = new NDArray(Uint8Array.of(0, 4, 4, 1, 1, 0), [6], 'uint8');
  for (const kind of ['area', 'diameter']) {
    assert.deepEqual(m[`${kind}_opening`](line, 2), expected);
    assert.deepEqual(m[`${kind}_opening`](line, 2, -10, parent, order), expected);
    assert.deepEqual(m[`${kind}_closing`](invert(line), 2), invert(expected));
    assert.deepEqual(m[`${kind}_closing`](invert(line), 2, 1, parent, order), invert(expected));
  }
  assert.deepEqual(parent.data, i64([0, 3, 1, 0, 3, 0]));
  assert.deepEqual(order.data, i64([0, 5, 3, 4, 1, 2]));
});

test('only connectivity four joins opposite corners of a 4D unit cell', () => {
  const image = new NDArray(new Uint8Array(16), [2, 2, 2, 2], 'uint8');
  image.data[0] = image.data[15] = 9;
  const zero = new Uint8Array(16);
  for (const connectivity of [1, 2, 3, 4]) {
    const connected = connectivity === 4;
    const tree = m.max_tree(image, connectivity);
    const parent = new BigInt64Array(16).fill(1n);
    if (connected) parent[15] = 0n;
    assert.deepEqual(tree[0].shape, image.shape);
    assert.deepEqual(tree[0].data, parent);
    assert.deepEqual(tree[1].shape, [16]);
    assert.deepEqual(tree[1].data, i64([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 15]));
    const labels = new BigUint64Array(16);
    labels[0] = connected ? 1n : 2n;
    labels[15] = 1n;
    assert.deepEqual(m.max_tree_local_maxima(image, connectivity).data, labels);
    assert.deepEqual(m.max_tree_local_maxima(image, 1, ...tree).data, labels);
    for (const kind of ['area', 'diameter']) {
      const expected = connected ? image.data : zero;
      assert.deepEqual(m[`${kind}_opening`](image, 2, connectivity).data, expected);
      assert.deepEqual(m[`${kind}_opening`](image, 2, 1, ...tree).data, expected);
      const closed = expected.map(v => 255 - v);
      assert.deepEqual(m[`${kind}_closing`](invert(image), 2, connectivity).data, closed);
      assert.deepEqual(m[`${kind}_closing`](invert(image), 2, 1, ...tree).data, closed);
    }
  }
});

test('diameter compares longest occupied axis, not volume or flattened distance', () => {
  const shape = [4, 2, 1, 2];
  const line = new NDArray(new Uint8Array(16), shape, 'uint8');
  for (const i of [0, 4, 8, 12]) line.data[i] = 7;
  assert.deepEqual(m.diameter_opening(line, 4), line);
  const square = new NDArray(new Uint8Array(16), shape, 'uint8');
  square.data.fill(7, 12);
  assert.deepEqual(m.area_opening(square, 4), square);
  assert.deepEqual(m.diameter_opening(square, 3).data, new Uint8Array(16));
  assert.deepEqual(m.diameter_opening(square, 3, 1, ...m.max_tree(square)).data, new Uint8Array(16));
});

test('wide integer order and singleton thresholds use exact input dtype', () => {
  const hi = (1n << 64n) - 1n;
  const image = new NDArray(BigUint64Array.of(hi, hi - 2n, hi - 1n, hi), [1, 2, 1, 2], 'uint64');
  assert.deepEqual(m.max_tree(image)[1].data, i64([1, 2, 0, 3]));
  for (const shape of [[1], [1, 1, 1, 1]]) {
    const a = new NDArray(Float32Array.of(0.75), shape, 'float32');
    assert.deepEqual(m.max_tree(a)[0].data, i64([0]));
    assert.deepEqual(m.max_tree_local_maxima(a).data, u64([1]));
    assert.deepEqual(m.area_opening(a, NaN), a);
    assert.deepEqual(m.diameter_opening(a, 2).data, Float32Array.of(0));
    assert.deepEqual(m.area_closing(a, Infinity).data, Float32Array.of(1));
  }
});

test('binary closings use logical complements, including the filtered root', () => {
  const a = new NDArray(Uint8Array.of(1, 0, 1, 1), [1, 2, 1, 2], 'bool');
  const full = new NDArray(new Uint8Array(4).fill(1), a.shape, 'bool');
  const tree = m.max_tree(new NDArray(Uint8Array.of(0, 1, 0, 0), a.shape, 'bool'));
  assert.deepEqual(m.area_closing(a, 2), full);
  assert.deepEqual(m.diameter_closing(a, 2, 1, ...tree), full);
  assert.deepEqual(m.area_closing(a, 5), full);
});

test('invalid geometry, non-integral connectivity, and invalid supplied trees are rejected', () => {
  assert.throws(() => m.max_tree(new Uint8Array(0)), /empty/i);
  assert.throws(() => m.max_tree(new NDArray(Uint8Array.of(1), [1, 1, 1, 1, 1], 'uint8')), /rank/i);
  assert.throws(() => m.max_tree(Float64Array.of(0, NaN, 1)), /finite/i);
  const a = new NDArray(Uint8Array.of(1, 3, 2, 0), [1, 2, 2, 1], 'uint8');
  const [parent, order] = m.max_tree(a);
  assert.throws(() => m.max_tree(a, 1.5), /connectivity/i);
  assert.throws(() => m.area_opening(a, 2, 1, parent, order.data.slice(1)), /size/i);
  assert.throws(() => m.diameter_opening(a, 2, 1, parent, [3, 0, 2.5, 1]), /index/i);
  assert.throws(() => m.max_tree_local_maxima(a, 1, parent, order.data.slice().reverse()), /permutation/i);
  assert.throws(() => m.area_closing(a, 2, 1, parent, order), /permutation/i);
  parent.data[0] = 4n;
  assert.throws(() => m.max_tree_local_maxima(a, 1, parent, order), /bounds/i);
});
