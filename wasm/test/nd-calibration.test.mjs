import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { initSlimCV } from '@slimcv/wasm';

let sdk;
before(async () => { sdk = await initSlimCV(); });
after(async () => { await sdk?.destroy(); });

test('four-corner calibration recovers the camera and distinguishes invalid views from an iteration limit', () => {
  const board = [[0, 0, 0], [0.25, 0, 0], [0.25, 0.25, 0], [0, 0.25, 0]];
  const K = [[720, 0, 325], [0, 715, 238], [0, 0, 1]];
  const rotations = [[0.2, -0.15, 0.08], [-0.25, 0.18, -0.12], [0.12, 0.28, 0.3],
    [-0.18, -0.22, 0.15], [0.3, 0.05, -0.25]];
  const translations = [[-0.15, -0.1, 0.85], [-0.1, -0.12, 0.95], [-0.2, -0.08, 1.05],
    [-0.12, -0.14, 0.9], [-0.18, -0.09, 1.1]];
  const boards = rotations.map(() => board);
  const images = rotations.map((r, i) => sdk.calib3d.project_points(board, r, translations[i], K));
  const fit = sdk.calib3d.calibrate_camera(boards, images);
  assert.ok(fit.converged && fit.rms < 1e-8);
  for (const [actual, expected] of [[fit.camera_matrix, K], [fit.rvecs, rotations], [fit.tvecs, translations]]) {
    assert.deepEqual(actual.shape, [expected.length, 3]);
    expected.flat().forEach((v, i) => assert.ok(Math.abs(v - actual.data[i]) < 1e-6));
  }

  images.at(-1).data[0] += 3;
  const partial = sdk.calib3d.calibrate_camera(boards, images, null, { n_dist: 0, max_iters: 1 });
  assert.ok(!partial.converged && Number.isFinite(partial.rms));
  assert.deepEqual(partial.rvecs.shape, [boards.length, 3]);
  assert.deepEqual(partial.tvecs.shape, [boards.length, 3]);

  images.at(-1).data.fill(0);
  assert.throws(() => sdk.calib3d.calibrate_camera(boards, images), /calibrate_camera/);
});
