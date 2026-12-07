import assert from 'node:assert/strict';
import test from 'node:test';
import { initSlimCV } from '@slimcv/wasm';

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
