import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

const high = 2 ** 20;
const truth = Int32Array.of(high, 2, high, 2, 2, 5, high);
const prediction = Int32Array.of(2, high, 2, 2, high, 8, high + 3);

function checkSparseTable(options, expectedWeights) {
  const table = sdk.metrics.contingency_table(truth, prediction, options);
  assert.deepEqual(table.shape, [high + 1, high + 4]);
  const indptr = new Int32Array(high + 2);
  indptr.fill(2, 3, 6);
  indptr.fill(3, 6, high + 1);
  indptr[high + 1] = 5;
  assert.deepEqual(table.indptr.data, indptr);
  assert.deepEqual(table.indices.data, Int32Array.of(2, high, 8, 2, high + 3));
  assert.deepEqual(table.data.data, Float64Array.from(expectedWeights));
}

test('large sparse labels keep their original coordinates and duplicate counts', () => {
  checkSparseTable({}, [1, 2, 1, 2, 1]);
});

test('ignored labels retain their coordinates, including both shape maxima', () => {
  checkSparseTable({ ignore_labels: [high] }, [1, 2, 1, 0, 0]);
  checkSparseTable({ ignore_labels: [high], normalize: true }, [0.25, 0.5, 0.25, 0, 0]);
});

test('normalization weights each sample before duplicate coordinates are combined', () => {
  const predictions = Int32Array.of(2, high, high, 2, high, high, high, 2, high, high);
  const table = sdk.metrics.contingency_table(new Int32Array(10), predictions, { normalize: true });
  assert.deepEqual(table.shape, [1, high + 1]);
  assert.deepEqual(table.indptr.data, Int32Array.of(0, 2));
  assert.deepEqual(table.indices.data, Int32Array.of(2, high));
  assert.deepEqual(table.data.data, Float64Array.of(0.1 + 0.1 + 0.1, 0.7));
});

test('normalization with every sample ignored retains NaN weights', () => {
  const table = sdk.metrics.contingency_table(Int32Array.of(2, 2), Int32Array.of(high, high), {
    ignore_labels: [2], normalize: true,
  });
  assert.deepEqual(table.shape, [3, high + 1]);
  assert.deepEqual(table.indptr.data, Int32Array.of(0, 0, 0, 1));
  assert.deepEqual(table.indices.data, Int32Array.of(high));
  assert.equal(table.data.data.length, 1);
  assert.ok(Number.isNaN(table.data.data[0]));
});

test('public CSR rejects negative coordinates, including ignored rows', () => {
  const table = sdk.metrics.contingency_table;
  assert.throws(() => table(Int32Array.of(-1), Int32Array.of(2), { ignore_labels: [-1] }), /negative/i);
  assert.throws(() => table(Int32Array.of(2), Int32Array.of(-1)), /negative/i);
});

test('public CSR checks both shape extents before narrowing to int32', () => {
  const table = sdk.metrics.contingency_table;
  const zero = Int32Array.of(0);
  const max = 2 ** 31 - 1;
  const widest = table(zero, Int32Array.of(max - 1));
  assert.deepEqual(widest.shape, [1, max]);
  assert.deepEqual(widest.indptr.data, Int32Array.of(0, 1));
  assert.deepEqual(widest.indices.data, Int32Array.of(max - 1));
  assert.deepEqual(widest.data.data, Float64Array.of(1));
  assert.throws(() => table(Int32Array.of(max), zero), /int32/i);
  assert.throws(() => table(zero, BigInt64Array.of(2n ** 40n)), /int32/i);
});
