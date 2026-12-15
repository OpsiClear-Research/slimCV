import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

test('zero alpha-expansion iterations return the supplied labels or the per-pixel unary minima', () => {
  const solve = sdk.segmentation.alpha_expansion;
  const unary = [[[0, 3], [4, 0]], [[1, 3], [0, 4]]];
  const warm = solve(unary, 0, 0, { max_iters: 0, init_labels: [[1, 0], [1, 1]] });
  assert.deepEqual(warm.shape, [2, 2]);
  assert.equal(warm.dtype, 'int64');
  assert.deepEqual(warm.data, BigInt64Array.of(1n, 0n, 1n, 1n));
  const minima = BigInt64Array.of(0n, 1n, 0n, 0n);
  assert.deepEqual(solve(unary, 0, 0, { max_iters: 0, init_labels: null }).data, minima);
  assert.deepEqual(solve(unary, 0, 0, 0, { init_labels: warm.astype('uint16') }).data, warm.data);
  assert.deepEqual(solve(unary, 0, 0, 1, { init_labels: warm }).data, minima);
  assert.deepEqual(warm.data, BigInt64Array.of(1n, 0n, 1n, 1n));
});

test('alpha-expansion rejects invalid initial labels without coercion or wasm32 index wrapping', () => {
  const solve = sdk.segmentation.alpha_expansion;
  const unary = [[[0, 1]]];
  const initialized = init_labels => solve(unary, 0, 0, { max_iters: 0, init_labels });
  assert.deepEqual(initialized([[1]]).data, BigInt64Array.of(1n));
  for (const labels of [[1], [[0, 1]], NDArray.ones([1], 'uint8')]) {
    assert.throws(() => initialized(labels), /init_labels.*shape/);
  }
  for (const labels of [[[0.5]], [[NaN]], [['1']], NDArray.ones([1, 1], 'float32'), NDArray.ones([1, 1], 'bool')]) {
    assert.throws(() => initialized(labels), /init_labels.*integer/);
  }
  for (const labels of [
    [[-1]], [[2]], new NDArray(Int16Array.of(-1), [1, 1], 'int16'),
    new NDArray(BigInt64Array.of(2n ** 32n + 1n), [1, 1], 'int64'),
    new NDArray(BigUint64Array.of(2n ** 63n), [1, 1], 'uint64'),
  ]) {
    assert.throws(() => initialized(labels), /init_labels.*range/);
  }
  for (const max_iters of [-1, 0.5, 2 ** 32]) {
    assert.throws(() => solve(unary, 0, 0, { max_iters }), /max_iters/);
  }
});
