import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

function assertClose(actual, shape, expected) {
  assert.equal(actual.dtype, 'float64');
  assert.deepEqual(actual.shape, shape);
  assert.equal(actual.size, expected.length);
  for (let i = 0; i < actual.size; ++i) {
    assert.ok(Math.abs(actual.data[i] - expected[i]) < 1e-11, `pixel ${i}: ${actual.data[i]} != ${expected[i]}`);
  }
}

test('nonlocal means preserves integer intensities only when requested', () => {
  const image = new NDArray(new Int16Array(64).fill(-123), [8, 8], 'int16');
  const opts = { patch_size: 3, patch_distance: 2 };
  assertClose(sdk.restoration.denoise_nl_means(image, opts), image.shape, Array(64).fill(-123 / 32767));
  assertClose(sdk.restoration.denoise_nl_means(image, { ...opts, preserve_range: true }), image.shape, image.data);
});

test('explicit wavelet sigma is in input units unless rescale_sigma is false', () => {
  const image = new NDArray(new Uint8Array([0, 255, 0, 255, 0, 255, 0, 255]), [8], 'uint8');
  const opts = { sigma: 10, method: 'VisuShrink', mode: 'hard', wavelet_levels: 1 };
  for (const extra of [{}, { rescale_sigma: true }]) {
    assertClose(sdk.restoration.denoise_wavelet(image, { ...opts, ...extra }), image.shape, [0, 1, 0, 1, 0, 1, 0, 1]);
  }
  assertClose(sdk.restoration.denoise_wavelet(image, { ...opts, rescale_sigma: false }), image.shape, Array(8).fill(0.5));
});

test('signed wavelet scaling accounts for clipping without wrapping the original span', () => {
  const image = new NDArray(new Int8Array([-128, 127, -60, 80]), [4], 'int8');
  // Soft thresholding one Haar level moves each member of a pair by threshold / sqrt(2).
  const shift = (10 * 2 / 255) * Math.sqrt(Math.log(4));
  const result = sdk.restoration.denoise_wavelet(image, { sigma: 10, method: 'VisuShrink', wavelet_levels: 1 });
  assertClose(result, image.shape, [-1 + shift, 1 - shift, -60 / 127 + shift, 80 / 127 - shift]);
});

test('constant integer wavelets stay finite with estimated or supplied sigma', () => {
  const image = new NDArray(new Uint8Array(24).fill(73), [4, 6], 'uint8');
  for (const options of [{}, { sigma: 3 }, { sigma: 3, rescale_sigma: false }]) {
    assertClose(sdk.restoration.denoise_wavelet(image, options), image.shape, Array(24).fill(73 / 255));
  }
});

test('YCbCr wavelets rescale sigma in the transformed channels', () => {
  const rgb = [0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0];
  const image = new NDArray(new Uint8Array(rgb), [2, 2, 3], 'uint8');
  const opts = { channel_axis: -1, convert2ycbcr: true, sigma: 150, method: 'VisuShrink', mode: 'hard', wavelet_levels: 1 };
  assertClose(sdk.restoration.denoise_wavelet(image, opts), image.shape, rgb.map(v => v / 255));
  assertClose(sdk.restoration.denoise_wavelet(image, { ...opts, rescale_sigma: false }), image.shape, Array(12).fill(0.5));
});
