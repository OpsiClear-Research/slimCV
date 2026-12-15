import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

function assertGray(actual, shape, expected) {
  assert.deepEqual(actual.shape, shape);
  assert.equal(actual.dtype, 'float64');
  expected.forEach((value, i) => {
    assert.ok(Math.abs(actual.data[i] - value) < 1e-14, `pixel ${i}: ${actual.data[i]} vs ${value}`);
  });
}

for (const format of ['png', 'tiff']) {
  test(`${format} normalizes uint16 RGB and composites unassociated alpha over white`, () => {
    const rgb = new NDArray(Uint16Array.of(65535, 65535, 65535, 32768, 0, 65535), [1, 2, 3], 'uint16');
    const bytes = sdk.io.imencode(format, rgb);
    assert.deepEqual(sdk.io.imdecode(bytes).data, rgb.data);
    assertGray(sdk.io.imdecode(bytes, true), [1, 2], [1, 0.2125 * 32768 / 65535 + 0.0721]);

    const rgba = new NDArray(Uint16Array.of(
      65535, 0, 0, 0, 0, 0, 0, 65535, 0, 32768, 0, 32767,
    ), [1, 3, 4], 'uint16');
    const alpha = 32767 / 65535;
    assertGray(sdk.io.imread(sdk.io.imencode(format, rgba), true), [1, 3],
      [1, 0, (1 - alpha) + alpha * 0.7154 * (32768 / 65535)]);
  });
}

test('PNG gray + alpha uses the sample range for both planes', () => {
  for (const [dtype, ArrayType, max] of [['uint8', Uint8Array, 255], ['uint16', Uint16Array, 65535]]) {
    const pixels = new NDArray(ArrayType.of(0, 0, 0, max, max / 3, max / 5), [1, 3, 2], dtype);
    const bytes = sdk.io.encode_png(pixels);
    assert.deepEqual(sdk.io.decode_png(bytes).data, pixels.data);
    assertGray(sdk.io.imdecode(bytes, true), [1, 3], [1, 0, 4 / 5 + 1 / 15]);
  }
});

test('TIFF gray + alpha uses the channel metadata even when the encoder cannot emit two samples', () => {
  // Classic little-endian TIFF: one strip of three uint16 gray/alpha pairs.
  const stripOffset = 8 + 2 + 9 * 12 + 4;
  const words = [
    0x4949, 42, 8, 0, 9,
    256, 4, 1, 0, 3, 0,            // width
    257, 4, 1, 0, 1, 0,            // height
    258, 3, 2, 0, 16, 16,          // bits per sample
    259, 3, 1, 0, 1, 0,            // uncompressed
    262, 3, 1, 0, 1, 0,            // black is zero
    273, 4, 1, 0, stripOffset, 0,
    277, 3, 1, 0, 2, 0,            // samples per pixel
    279, 4, 1, 0, 12, 0,           // strip byte count
    338, 3, 1, 0, 2, 0,            // unassociated alpha
    0, 0,
    0, 0, 0, 65535, 21845, 13107,
  ];
  const bytes = Uint8Array.from(words.flatMap(v => [v & 255, v >>> 8]));
  assertGray(sdk.io.imdecode(bytes, true), [1, 3], [1, 0, 4 / 5 + 1 / 15]);
});

test('TIFF as_gray preserves narrow grayscale stacks and converts color stacks page by page', () => {
  const gray = new NDArray(Uint16Array.of(10, 20, 30, 40, 50, 60), [2, 1, 3, 1], 'uint16');
  const decoded = sdk.io.imdecode(sdk.io.encode_tiff(gray), true);
  assert.deepEqual(decoded.shape, [2, 1, 3]);
  assert.deepEqual(decoded.data, gray.data);

  const rgb = new NDArray(Uint16Array.of(65535, 0, 0, 0, 65535, 0), [2, 1, 1, 3], 'uint16');
  assertGray(sdk.io.imdecode(sdk.io.encode_tiff(rgb), true), [2, 1, 1], [0.2125, 0.7154]);
});
