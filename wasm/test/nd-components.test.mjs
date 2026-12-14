import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV({ numThreads: 2 }); });
after(async () => { await sdk?.destroy(); });

for (const rank of [1, 2, 3, 4]) {
  test(`${rank}D components span the first axis, with an isolated site at the end`, () => {
    const shape = Array(rank).fill(4);
    const firstStride = 4 ** (rank - 1);
    const mask = NDArray.zeros(shape, 'bool');
    mask.data[0] = mask.data[firstStride] = mask.data[mask.size - 1] = 1;
    const expected = new Int32Array(mask.size);
    expected[0] = expected[firstStride] = 1;
    expected[mask.size - 1] = 2;
    for (const label of [sdk.measure.label, sdk.morphology.label]) {
      for (const input of [mask, mask.astype('int16')]) {
        const [labels, count] = label(input, null, true, 1);
        assert.deepEqual(labels.shape, shape);
        assert.deepEqual(labels.data, expected);
        assert.equal(count, 2);
      }
    }
    const out = NDArray.zeros(shape, 'bool');
    assert.equal(sdk.morphology.remove_small_objects(mask, { max_size: 1, out }), out);
    assert.deepEqual(out.data, Uint8Array.from(expected, v => Number(v === 1)));
    const inverse = new NDArray(Uint8Array.from(mask.data, v => 1 - v), shape, 'bool');
    const filled = sdk.morphology.remove_small_holes(inverse, { max_size: 1, out: inverse });
    assert.equal(filled, inverse);
    assert.deepEqual(filled.data, Uint8Array.from(expected, v => Number(v !== 1)));
  });
}

test('4D diagonal connectivity counts exactly the changed axes', () => {
  const shape = [3, 3, 3, 3];
  for (const [cost, second] of [[1, 27], [2, 36], [3, 39], [4, 40]]) {
    const mask = NDArray.zeros(shape, 'bool');
    mask.data[0] = mask.data[second] = 1;
    const inverted = new NDArray(Uint8Array.from(mask.data, v => 1 - v), shape, 'bool');
    const keys = new NDArray(Int16Array.from(mask.data, v => v ? 0 : -3), shape, 'int16');
    for (let conn = 1; conn <= 4; ++conn) {
      const expected = new Int32Array(mask.size);
      expected[0] = 1;
      expected[second] = conn >= cost ? 1 : 2;
      for (const label of [sdk.measure.label, sdk.morphology.label]) {
        for (const [input, bg] of [[inverted, 1], [keys, -3]]) {
          const [result, count] = label(input, bg, true, conn);
          assert.equal(count, expected[second]);
          assert.deepEqual(result.data, expected);
        }
      }
      const options = { max_size: 1, connectivity: conn };
      const kept = sdk.morphology.remove_small_objects(mask, options);
      assert.deepEqual(kept.data, conn >= cost ? mask.data : new Uint8Array(mask.size));
      const filled = sdk.morphology.remove_small_holes(keys, options);
      assert.equal(filled.dtype, 'bool');
      assert.deepEqual(filled.data, conn >= cost ? inverted.data : new Uint8Array(mask.size).fill(1));
    }
  }
});

test('4D singleton axes retain C order, rank and full integer keys on wasm32', () => {
  const shape = [2, 3, 1, 1];
  const high = 2n ** 40n + 1n;
  const keys = new NDArray(BigUint64Array.of(1n, high, 0n, 1n, 0n, 9n), shape, 'uint64');
  for (const label of [sdk.measure.label, sdk.morphology.label]) {
    const [result, count] = label(keys, null, true, 4);
    assert.deepEqual(result.shape, shape);
    assert.deepEqual(result.data, Int32Array.of(1, 2, 0, 1, 0, 3));
    assert.equal(count, 3);
    assert.deepEqual(label(keys, Number(high)).data, Int32Array.of(1, 0, 2, 1, 2, 3));
    for (const invalid of [0, 5]) assert.throws(() => label(keys, null, false, invalid), /connectivity/i);
    const [empty, n] = label(NDArray.zeros([2, 0, 3, 1], 'int16'), null, true);
    assert.deepEqual(empty.shape, [2, 0, 3, 1]);
    assert.equal(n, 0);
  }
  const filtered = sdk.morphology.remove_small_objects(keys, { max_size: 1 });
  assert.deepEqual(filtered.data, BigUint64Array.of(1n, 0n, 0n, 1n, 0n, 0n));
});

test('4D clear_border follows components rather than deleting unrelated equal keys', () => {
  const keys = NDArray.zeros([6, 6, 6, 6], 'int16');
  const at = (a, b, c, d) => ((a * 6 + b) * 6 + c) * 6 + d;
  keys.data[at(0, 1, 1, 1)] = keys.data[at(1, 2, 2, 2)] = keys.data[at(4, 3, 3, 3)] = 42;
  const expected = new Int16Array(keys.size);
  expected[at(4, 3, 3, 3)] = 42;
  assert.deepEqual(sdk.segmentation.clear_border(keys).data, expected);
});
