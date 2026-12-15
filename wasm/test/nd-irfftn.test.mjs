import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

test('irfftn crops each spectrum separately and defaults to the trailing axes of s', () => {
  const spectra = sdk.fft.rfftn([[0, 0, 0, 0], [1, 1, 1, 1]], [1]);
  for (const axes of [null, -1]) {
    const out = sdk.fft.irfftn(spectra, [2], axes);
    assert.deepEqual(out.shape, [2, 2]);
    [0, 0, 2, 2].forEach((v, i) => assert.ok(Math.abs(v - out.data[i]) < 1e-12));
  }
});

test('irfftn zero-pads short spectra at odd lengths and respects ortho scaling', () => {
  const x = new NDArray(Float32Array.of(3, 0, 1, 2, 7, 0, -3, 4), [2, 2], 'complex64');
  const out = sdk.fft.irfftn(x, [7], null, 'ortho');
  assert.deepEqual(out.shape, [2, 7]);
  assert.equal(out.dtype, 'float32');
  for (let b = 0; b < 2; ++b) {
    const [dc, , re, im] = x.data.subarray(4 * b, 4 * b + 4);
    for (let j = 0; j < 7; ++j) {
      const angle = 2 * Math.PI * j / 7;
      const expected = (dc + 2 * (re * Math.cos(angle) - im * Math.sin(angle))) / Math.sqrt(7);
      assert.ok(Math.abs(out.data[7 * b + j] - expected) < 1e-5);
    }
  }
});

test('irfftn crops the first packed axis while padding a different axis across batches', () => {
  const data = new Float64Array(3 * 2 * 2 * 2);
  data.fill(99, 16);  // discarded packed frequency
  for (let b = 0; b < 2; ++b) data.set([1 + b, -1], (2 + b) * 4 + 2);
  const x = new NDArray(data, [3, 2, 2], 'complex128');
  const out = sdk.fft.irfftn(x, [5, 3], [-1, 0], 'forward');
  assert.deepEqual(out.shape, [3, 2, 5]);
  for (let i = 0; i < 3; ++i) {
    for (let b = 0; b < 2; ++b) {
      for (let j = 0; j < 5; ++j) {
        const angle = 2 * Math.PI * (i / 3 + j / 5);
        const expected = 2 * ((1 + b) * Math.cos(angle) + Math.sin(angle));
        assert.ok(Math.abs(out.data[(i * 2 + b) * 5 + j] - expected) < 1e-11);
      }
    }
  }
});

test('irfftn rejects empty, mismatched and unrepresentable lengths instead of truncating them', () => {
  const x = sdk.fft.rfftn([[1, 2], [3, 4]]);
  for (const s of [[], [0], [-2], [1.5], [NaN], [2 ** 32], [2, 2, 2]]) {
    assert.throws(() => sdk.fft.irfftn(x, s), /axes|FFT/);
  }
  assert.throws(() => sdk.fft.irfftn(x, [3], [0, 1]), /axes/);
  assert.throws(() => sdk.fft.irfftn(x, [3], []), /axes/);
  assert.throws(() => sdk.fft.irfftn(x, [3], 0.5), /axes/);
});
