import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV({ numThreads: 2 }); });
after(async () => { await sdk?.destroy(); });

function slic(image, { axis, segments = 2, compactness = .25, spacing = null, sigma = 0,
                       start = 0, connect = true, maxSize = 3, zero = false } = {}) {
  return sdk.segmentation.slic(image, segments, compactness, 3, sigma, spacing, null,
    connect, 0, maxSize, zero, start, null, { channel_axis: axis });
}

test('SLIC on a signal: labels, channel order and component size', () => {
  const data = Uint8Array.of(0, 0, 0, 255, 255, 255, 255, 255);
  const signal = new NDArray(data, [8], 'uint8');
  const channels = new NDArray(new Uint8Array(16), [2, 8], 'uint8');
  channels.data.set(data, 8);
  const expected = Int32Array.of(0, 0, 0, 1, 1, 1, 1, 1);
  const labels = slic(signal, { axis: null });
  assert.deepEqual(labels.shape, [8]);
  assert.deepEqual(labels.data, expected);
  assert.deepEqual(slic(channels, { axis: 0 }).data, expected);
  assert.deepEqual(slic(channels.moveaxis(0, -1)).data, expected);
  assert.deepEqual(slic(channels, { axis: 0, spacing: [8], start: 1 }).data,
    Int32Array.of(1, 1, 1, 1, 2, 2, 2, 2));
  assert.deepEqual(slic(signal, { axis: null, segments: 1, maxSize: .25 }).data,
    Int32Array.of(0, 0, 1, 1, 2, 2, 3, 3));
});

test('SLIC distances and face connectivity use all four spatial axes', () => {
  for (let axis = 0; axis < 4; ++axis) {
    const shape = [2, 2, 2, 2];
    shape[axis] = 8;
    const stride = 2 ** (3 - axis);
    const position = i => Math.floor(i / stride) % 8;
    const data = Float32Array.from({ length: 64 }, (_, i) => Number(position(i) >= 3));
    const field = new NDArray(data, shape, 'float32');
    const multi = new NDArray(new Float32Array(128), [...shape, 2], 'float32');
    data.forEach((x, i) => { multi.data[2 * i + 1] = x; });
    for (const [distance, boundary] of [[1, 3], [8, 4]]) {
      const spacing = [1, 1, 1, 1];
      spacing[axis] = distance;
      const expected = Int32Array.from(data, (_, i) => Number(position(i) >= boundary));
      const result = slic(field, { axis: null, spacing });
      assert.deepEqual(result.shape, shape);
      assert.deepEqual(result.data, expected);
      assert.deepEqual(slic(multi, { spacing }).data, expected);
      assert.deepEqual(slic(multi.moveaxis(-1, 1), { axis: -4, spacing }).data, expected);
    }
  }
});

test('four-dimensional SLIC uses a single Cartesian grid with ordered ties', () => {
  const image = new NDArray(new Float64Array(4 ** 4), [4, 4, 4, 4], 'float64');
  // Centers start at 1 and 3 on each axis. Sites at 2 tie and select
  // the earlier center. Those memberships have the same centroids again.
  const expected = Int32Array.from(image.data, (_, p) => {
    let label = 0;
    for (let axis = 0; axis < 4; ++axis) {
      if (Math.floor(p / 4 ** axis) % 4 === 3) label += 2 ** axis;
    }
    return label;
  });
  const result = slic(image, { axis: null, segments: 16, connect: false, zero: true });
  assert.deepEqual(result.data, expected);
  assert.deepEqual(slic(image, { segments: 1 }).shape, [4, 4, 4]);
});

test('SLIC smooths each RGB channel with spatial sigma divided by spacing', () => {
  const data = Uint8Array.from({ length: 8 * 2 * 2 * 2 * 3 }, (_, i) =>
    (Math.floor(i / 24) < 3) === (i % 3 === 0) ? 255 : 0);
  const image = new NDArray(data, [8, 2, 2, 2, 3], 'uint8');
  const spacing = [2, 1, 1, .5];
  const result = slic(image, { spacing, sigma: .5, compactness: 10 });
  assert.deepEqual(result.shape, [8, 2, 2, 2]);
  assert.deepEqual(result.data, Int32Array.from({ length: 64 }, (_, i) => Number(i >= 24)));
  const shifted = slic(image.moveaxis(-1, 2), {
    axis: 2, spacing, sigma: [.25, .5, .5, 1], compactness: 10,
  });
  assert.deepEqual(shifted.data, result.data);
});

test('SLIC checks spatial metadata independently from channel dimensions', () => {
  const image = new NDArray(new Uint8Array(32), [2, 2, 2, 2, 2], 'uint8');
  assert.throws(() => slic(image, { axis: null }), /spatial/);
  assert.throws(() => slic(image, { axis: -6 }), /channel_axis/);
  assert.throws(() => slic(image, { axis: 5 }), /channel_axis/);
  assert.throws(() => slic(image, { sigma: [1, 1, 1, 1, 1] }), /sigma/);
  assert.throws(() => slic(image, { spacing: [1, 1, 1] }), /spacing/);
  assert.throws(() => slic(image, { spacing: [1, 1, 1, 0] }), /spacing/);
  assert.throws(() => slic(image, { start: 2 }), /start_label/);
  assert.throws(() => slic(new Uint8Array(7)), /spatial/);
});
