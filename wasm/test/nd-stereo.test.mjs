import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV, NDArray } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

const Q = new NDArray(Float64Array.of(
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
), [4, 4], 'float64');

test('positive matcher sentinel survives WLS without support and is optional in reprojection', () => {
  const disp = new NDArray(Float64Array.of(4, NaN, 5.25), [1, 3], 'float64');
  const guide = NDArray.zeros(disp.shape, 'uint8');
  const filtered = sdk.calib3d.filter_disparity_wls(disp, guide, { lambda_reg: 0, min_disparity: 5 });
  assert.deepEqual(filtered.data, Float64Array.of(4, 4, 5.25));
  const xyz = sdk.calib3d.reproject_image_to_3d(filtered, Q, true, 5);
  assert.deepEqual(xyz.data, Float64Array.of(0, 0, 10000, 0, 0, 10000, 2, 0, 5.25));
  const raw = sdk.calib3d.reproject_image_to_3d(filtered, Q, { min_disparity: 5 });
  assert.deepEqual(raw.data, Float64Array.of(0, 0, 4, 1, 0, 4, 2, 0, 5.25));
});

test('a valid negative disparity fills holes and reprojects in pixels', () => {
  const disp = new NDArray(Float64Array.of(-5, -3.5, -5), [1, 3], 'float64');
  const guide = NDArray.zeros(disp.shape, 'uint8');
  const filtered = sdk.calib3d.filter_disparity_wls(disp, guide, 8000, 1.5, -4);
  const xyz = sdk.calib3d.reproject_image_to_3d(filtered, Q, {
    handle_missing_values: true, min_disparity: -4,
  });
  for (const z of [xyz.data[2], xyz.data[5], xyz.data[8]]) {
    assert.ok(Math.abs(z + 3.5) < 1e-12);
  }
});
