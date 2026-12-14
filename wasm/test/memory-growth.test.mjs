import assert from 'node:assert/strict';
import test from 'node:test';
import { initSlimCV } from '@slimcv/wasm';

test('heap uploads own their bytes and preserve subviews, conversions and overlap', async () => {
  const sdk = await initSlimCV();
  try {
    const words = new Uint32Array(new SharedArrayBuffer(24));
    words.set([99, 0x7fc01234, 0x80000000, 0x3f800000, 0xff800000, 77]);
    const floats = new Float32Array(words.buffer, 4, 4);
    const image = sdk.toHeapArray(floats, [2, 2]);
    try {
      const bits = new Uint32Array(image.data.buffer, image.ptr, 4);
      assert.equal(image.dtype, 'float32');
      assert.deepEqual(image.shape, [2, 2]);
      assert.deepEqual(bits, words.subarray(1, 5));
      floats.fill(3);
      assert.equal(bits[0], 0x7fc01234);
      image.copyFrom(floats);
      assert.deepEqual(image.data, Float32Array.of(3, 3, 3, 3));
      image.copyFrom(Float32Array.of(4, 5));
      assert.deepEqual(image.data, Float32Array.of(4, 5, 0, 0));
      assert.throws(() => image.copyFrom(new Float32Array(5)), RangeError);
      assert.deepEqual(image.data, Float32Array.of(4, 5, 0, 0));
      image.copyFrom(Uint16Array.of(65535, 2, 3, 4));
      assert.deepEqual(image.data, Float32Array.of(65535, 2, 3, 4));
    } finally { image.dispose(); }
    assert.throws(() => image.copyFrom(floats), /disposed/);

    const bytes = sdk.toHeapArray(Uint8ClampedArray.of(4, 9, 7, 1, 5));
    const shifted = new sdk.HeapNDArray(sdk.raw, 0, bytes.ptr + 1, [4], 'uint8', false);
    try {
      shifted.copyFrom(bytes.data.subarray(0, 4));
      assert.deepEqual(bytes.data, Uint8Array.of(4, 4, 9, 7, 1));
    } finally { shifted.dispose(); bytes.dispose(); }

    const big = sdk.toHeapArray(BigUint64Array.of(2n ** 63n + 1n, 2n ** 64n - 1n));
    try {
      assert.deepEqual(big.data, BigUint64Array.of(2n ** 63n + 1n, 2n ** 64n - 1n));
      big.copyFrom(BigUint64Array.of(2n ** 62n + 5n, 0n));
      assert.equal(big.data[0], 2n ** 62n + 5n);
    } finally { big.dispose(); }

    const mask = sdk.toHeapArray(Uint8Array.of(0, 4, 255), [3], 'bool');
    try {
      assert.deepEqual(mask.data, Uint8Array.of(0, 4, 255));
      mask.copyFrom(Uint8ClampedArray.of(255, 0, 9));
      assert.deepEqual(mask.data, Uint8Array.of(255, 0, 9));
    } finally { mask.dispose(); }

    const complex = sdk.toHeapArray(Float32Array.of(0, -2, 7, 1), undefined, 'complex64');
    try {
      assert.deepEqual(complex.shape, [2]);
      assert.deepEqual(complex.data, Float32Array.of(0, -2, 7, 1));
    } finally { complex.dispose(); }
  } finally { await sdk.destroy(); }
});

test('pthread heap views and workers can use memory grown past 32 MiB', async () => {
  const sdk = await initSlimCV({ numThreads: 2 });
  let small;
  let large;
  try {
    assert.equal(sdk.hasPthreads(), true);
    assert.equal(sdk.getNumThreads(), 2);

    // Start the workers while the original heap and its views are still in use.
    small = sdk.allocHeapArray([65_536], 'uint8');
    const originalView = small.data;
    originalView[0] = 17;
    originalView[originalView.length - 1] = 48;
    const before = sdk.util.invert(small).data;
    assert.equal(before[0], 238);
    assert.equal(before.at(-1), 207);
    assert.ok(sdk.poolWorkersActive() > 0);

    const heap = sdk.raw.HEAPU8;
    assert.ok(heap.buffer instanceof SharedArrayBuffer);
    const originalBytes = heap.byteLength;
    large = sdk.allocHeapArray([Math.max(33_554_432, originalBytes) + 65_536], 'uint8');
    assert.ok(sdk.raw.HEAPU8.byteLength > originalBytes);

    assert.equal(small.data[0], 17);
    assert.equal(originalView.at(-1), 48);
    small.data[0] = 93;
    assert.equal(originalView[0], 93);
    originalView[0] = 64;
    assert.equal(sdk.raw.HEAPU8[small.ptr], 64);

    const grownView = large.data;
    grownView[0] = 10;
    grownView[grownView.length - 1] = 33;
    const lastAddress = large.ptr + grownView.length - 1;
    assert.ok(lastAddress >= originalBytes);
    assert.equal(sdk.raw.HEAPU8[lastAddress], 33);

    const dispatches = sdk.parallelDispatchCount();
    const after = sdk.util.invert(large).data;
    assert.ok(sdk.parallelDispatchCount() > dispatches);
    assert.equal(after[0], 245);
    assert.equal(after.at(-1), 222);
  } finally {
    large?.dispose();
    small?.dispose();
    await sdk.destroy();
  }
  assert.equal(sdk.poolWorkersActive(), 0);
});
