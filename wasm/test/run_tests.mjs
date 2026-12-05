import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { initSlimCV, NDArray } from '../dist/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, 'py_reference.json'), 'utf8'));

function maxAbsDiff(actualArr, expectedFlat) {
  const actual = actualArr.data;
  assert.equal(actual.length, expectedFlat.length, `Length mismatch: ${actual.length} vs ${expectedFlat.length}`);
  let m = 0;
  for (let i = 0; i < expectedFlat.length; ++i) {
    const d = Math.abs(Number(actual[i]) - expectedFlat[i]);
    if (Number.isNaN(d)) {
      throw new Error(`NaN at index ${i}: actual=${actual[i]} expected=${expectedFlat[i]}`);
    }
    if (d > m) m = d;
  }
  return m;
}

function assertArrayClose(actual, refEntry, name, atol = 1e-6) {
  assert.deepEqual(actual.shape, refEntry.shape, `${name}: shape mismatch`);
  const diff = maxAbsDiff(actual, refEntry.data);
  assert.ok(diff <= atol, `${name}: maxAbsDiff=${diff} > atol=${atol}`);
}

const sdk = await initSlimCV();
let passed = 0;
const failures = [];
async function check(label, fn) {
  process.stdout.write(`CHECK ${label}... `);
  try {
    await fn();
    ++passed;
    console.log('OK');
  } catch (err) {
    console.log('FAIL');
    const msg = (err && err.stack) ? err.stack : String(err);
    console.error(msg.split('\n').slice(0, 8).join('\n'));
    failures.push(`${label}: ${(err && err.message) || err}`);
  }
}

try {
  // 1. Runtime checks
  assert.equal(sdk.hasSimd128(), true, 'Expected SIMD128 enabled');
  assert.equal(sdk.hasPthreads(), true, 'Expected pthreads enabled');
  assert.equal(sdk.getNumThreads(), 1);
  ++passed;

  // Deterministic inputs matching generate_py_reference.py
  const imgU8Data = new Uint8Array(16 * 16);
  const imgF64Data = new Float64Array(16 * 16);
  const imgNoisyData = new Float64Array(16 * 16);
  for (let r = 0; r < 16; ++r) {
    for (let c = 0; c < 16; ++c) {
      const idx = r * 16 + c;
      imgU8Data[idx] = (idx * 13 + 7) & 255;
      const t = idx / 255.0;
      const base = 0.05 + 0.9 * t + 0.1 * Math.sin(r * 0.5 + c * 0.3);
      imgF64Data[idx] = base;
      imgNoisyData[idx] = Math.min(1.0, Math.max(0.0, base + 0.05 * Math.cos(base * 10.0)));
    }
  }
  const rgbU8Data = new Uint8Array(16 * 16 * 3);
  const rgbF64Data = new Float64Array(16 * 16 * 3);
  for (let r = 0; r < 16; ++r) {
    for (let c = 0; c < 16; ++c) {
      const idx = r * 16 + c;
      const rVal = imgU8Data[idx];
      const gVal = imgU8Data[((r + 13) % 16) * 16 + c];
      const bVal = imgU8Data[r * 16 + ((c + 11) % 16)];
      rgbU8Data[3 * idx] = rVal;
      rgbU8Data[3 * idx + 1] = gVal;
      rgbU8Data[3 * idx + 2] = bVal;
      rgbF64Data[3 * idx] = rVal / 255.0;
      rgbF64Data[3 * idx + 1] = gVal / 255.0;
      rgbF64Data[3 * idx + 2] = bVal / 255.0;
    }
  }
  const binData = new Uint8Array(16 * 16);
  for (let r = 3; r < 13; ++r) for (let c = 3; c < 13; ++c) binData[r * 16 + c] = 1;
  for (let r = 6; r < 10; ++r) for (let c = 6; c < 10; ++c) binData[r * 16 + c] = 0;
  binData[16 + 1] = 1;

  const imgU8 = new NDArray(imgU8Data, [16, 16], 'uint8');
  const imgF64 = new NDArray(imgF64Data, [16, 16], 'float64');
  const imgNoisy = new NDArray(imgNoisyData, [16, 16], 'float64');
  const rgbU8 = new NDArray(rgbU8Data, [16, 16, 3], 'uint8');
  const rgbF64 = new NDArray(rgbF64Data, [16, 16, 3], 'float64');
  const binImg = new NDArray(binData, [16, 16], 'bool');

  // 2. color (including metadata xyz_tristimulus_values)
  await check('color.rgb2gray_u8', () => assertArrayClose(sdk.color.rgb2gray(rgbU8), ref['color.rgb2gray_u8'], 'color.rgb2gray', 1e-10));
  await check('color.rgb2hsv', () => assertArrayClose(sdk.color.rgb2hsv(rgbF64), ref['color.rgb2hsv'], 'color.rgb2hsv', 1e-6));
  await check('color.rgb2lab', () => {
    const lab = sdk.color.rgb2lab(rgbF64);
    assertArrayClose(lab, ref['color.rgb2lab'], 'color.rgb2lab', 1e-5);
    const shiftedRgb = new NDArray(new Float64Array(rgbF64Data.length), [16, 16, 3], 'float64');
    for (let r = 0; r < 16; ++r) {
      const sr = (r + 15) % 16;
      for (let c = 0; c < 16; ++c) {
        for (let ch = 0; ch < 3; ++ch) shiftedRgb.data[(r * 16 + c) * 3 + ch] = rgbF64Data[(sr * 16 + c) * 3 + ch];
      }
    }
    const de = sdk.color.deltaE_cie76(lab, sdk.color.rgb2lab(shiftedRgb));
    assertArrayClose(de, ref['color.deltaE_cie76'], 'color.deltaE_cie76', 1e-5);
  });
  await check('color.xyz_tristimulus_values', () => {
    const wp = sdk.color.xyz_tristimulus_values({ illuminant: 'D65', observer: '2' });
    assert.ok(wp instanceof NDArray);
    assert.equal(wp.shape[0], 3);
  });

  // 3. exposure
  await check('exposure.adjust_gamma', () => assertArrayClose(sdk.exposure.adjust_gamma(imgF64, 1.7, 0.9), ref['exposure.adjust_gamma'], 'exposure.adjust_gamma', 1e-10));
  await check('exposure.equalize_hist', () => assertArrayClose(sdk.exposure.equalize_hist(imgU8), ref['exposure.equalize_hist'], 'exposure.equalize_hist', 1e-6));
  await check('exposure.match_histograms', () => {
    const targetData = new Float64Array(imgF64Data.length);
    for (let i = 0; i < imgF64Data.length; ++i) targetData[i] = imgF64Data[i] * imgF64Data[i];
    const matched = sdk.exposure.match_histograms(imgF64, new NDArray(targetData, [16, 16], 'float64'));
    assertArrayClose(matched, ref['exposure.match_histograms'], 'exposure.match_histograms', 1e-10);
  });

  // 4. filters & rank (incl LPIFilter2D)
  await check('filters.gaussian', () => assertArrayClose(sdk.filters.gaussian(imgF64, 1.2, 'reflect'), ref['filters.gaussian'], 'filters.gaussian', 1e-6));
  const sobelImg = sdk.filters.sobel(imgF64);
  await check('filters.sobel', () => assertArrayClose(sobelImg, ref['filters.sobel'], 'filters.sobel', 1e-10));
  await check('filters.threshold_otsu', () => {
    const th = sdk.filters.threshold_otsu(imgU8);
    assert.ok(Math.abs(Number(th) - ref['filters.threshold_otsu']) <= 1e-9);
  });
  const d1 = sdk.morphology.disk(1);
  await check('filters.rank.median', () => assertArrayClose(sdk.filters.rank.median(imgU8, d1), ref['filters.rank.median'], 'filters.rank.median', 0));
  await check('filters.rank.bilateral & generic', () => {
    const b = sdk.filters.rank.bilateral.mean_bilateral(imgU8, d1, { s0: 10, s1: 10 });
    const g = sdk.filters.rank.generic.mean(imgU8, d1);
    assert.deepEqual(b.shape, [16, 16]);
    assert.deepEqual(g.shape, [16, 16]);
  });
  await check('filters.LPIFilter2D', () => {
    const lpi = new sdk.filters.LPIFilter2D((r, c) => {
      const out = new Float64Array(r.size);
      for (let i = 0; i < r.size; ++i) {
        const rv = r.data[i];
        const cv = c.data[i];
        out[i] = 1.0 / (1.0 + rv * rv + cv * cv);
      }
      return new NDArray(out, r.shape, 'float64');
    });
    const filtered = lpi(imgF64);
    assert.deepEqual(filtered.shape, [16, 16]);
    assert.ok(filtered.data.every((v) => Number.isFinite(v)));
  });

  // 5. morphology (incl mirror_footprint)
  await check('morphology.disk', () => assertArrayClose(sdk.morphology.disk(3), ref['morphology.disk_3'], 'morphology.disk_3', 0));
  await check('morphology.binary_erosion', () => assertArrayClose(sdk.morphology.binary_erosion(binImg, d1), ref['morphology.binary_erosion'], 'morphology.binary_erosion', 0));
  await check('morphology.skeletonize', () => assertArrayClose(sdk.morphology.skeletonize(binImg), ref['morphology.skeletonize'], 'morphology.skeletonize', 0));
  await check('morphology.mirror_footprint', () => {
    const m = sdk.morphology.mirror_footprint(d1);
    assert.deepEqual(m.shape, d1.shape);
  });

  // 6. draw
  await check('draw.line & disk', () => {
    const [rr, cc] = sdk.draw.line(1, 2, 10, 14);
    assertArrayClose(rr, { shape: [ref['draw.line'].rr.length], data: ref['draw.line'].rr }, 'draw.line.rr', 0);
    assertArrayClose(cc, { shape: [ref['draw.line'].cc.length], data: ref['draw.line'].cc }, 'draw.line.cc', 0);
    const [drr, dcc] = sdk.draw.disk([8, 8], 4.0, { shape: [16, 16] });
    assert.equal(drr.size, ref['draw.disk'].rr.length);
    assert.equal(dcc.size, ref['draw.disk'].cc.length);
  });

  // 7. measure (incl 4 classes + regionprops)
  await check('measure.label, euler_number, shannon_entropy, moments', () => {
    const [lbl, num] = sdk.measure.label(binImg, null, true);
    assert.equal(num, ref['measure.label'].num);
    assertArrayClose(lbl, ref['measure.label'].labels, 'measure.label', 0);
    assert.equal(sdk.measure.euler_number(binImg, 2), ref['measure.euler_number']);
    assert.ok(Math.abs(sdk.measure.shannon_entropy(imgU8) - ref['measure.shannon_entropy']) < 1e-10);
    assertArrayClose(sdk.measure.moments(imgF64, 2), ref['measure.moments'], 'measure.moments', 1e-8);
    const props = sdk.measure.regionprops(lbl, imgF64);
    assert.equal(props.length, num);
    assert.ok(props[0].area > 0);
    const tbl = sdk.measure.regionprops_table(lbl, imgF64, ['label', 'area']);
    assert.equal(tbl.label.size, num);
  });
  await check('measure classes (CircleModel, EllipseModel, LineModelND, RansacModelProtocol)', () => {
    const pts = [];
    for (let i = 0; i < 12; ++i) {
      const a = (2 * Math.PI * i) / 12;
      pts.push([10 + 5 * Math.cos(a), 12 + 5 * Math.sin(a)]);
    }
    const cm = new sdk.measure.CircleModel();
    assert.equal(cm.estimate(pts), true);
    assert.ok(Math.abs(cm.radius - 5) < 1e-3);
    const em = new sdk.measure.EllipseModel();
    assert.equal(em.estimate(pts), true);
    const lm = new sdk.measure.LineModelND();
    assert.equal(lm.estimate([[0, 0, 0], [1, 2, 3], [2, 4, 6]]), true);
    const rp = new sdk.measure.RansacModelProtocol();
    assert.ok(rp instanceof sdk.measure.RansacModelProtocol);
  });

  // 8. metrics
  await check('metrics (MSE, PSNR, SSIM, Hausdorff)', () => {
    assert.ok(Math.abs(sdk.metrics.mean_squared_error(imgF64, imgNoisy) - ref['metrics.mean_squared_error']) < 1e-10);
    assert.ok(Math.abs(sdk.metrics.peak_signal_noise_ratio(imgF64, imgNoisy, { data_range: 1.0 }) - ref['metrics.peak_signal_noise_ratio']) < 1e-8);
    assert.ok(Math.abs(sdk.metrics.structural_similarity(imgF64, imgNoisy, { data_range: 1.0 }) - ref['metrics.structural_similarity']) < 1e-4);
    const hd = sdk.metrics.hausdorff_distance(binImg, sdk.morphology.binary_dilation(binImg, d1));
    assert.ok(Math.abs(hd - ref['metrics.hausdorff_distance']) < 1e-10);
  });

  // 9. segmentation
  await check('segmentation (watershed, slic, felzenszwalb)', () => {
    const markers = NDArray.zeros([16, 16], 'int32');
    markers.data[0] = 1;
    markers.data[8 * 16 + 8] = 2;
    assertArrayClose(sdk.segmentation.watershed(sobelImg, markers), ref['segmentation.watershed'], 'segmentation.watershed', 0);
    assertArrayClose(
      sdk.segmentation.slic(rgbF64, 8, 5.0, 10, 0, null, null, true, 0.5, 3, false, 1),
      ref['segmentation.slic'],
      'segmentation.slic',
      0,
    );
    assertArrayClose(sdk.segmentation.felzenszwalb(rgbF64, 50, 0.5, 10), ref['segmentation.felzenszwalb'], 'segmentation.felzenszwalb', 0);
  });

  // 10. transform (incl all 9 transform classes)
  await check('transform (resize, radon, hough_line + 9 classes)', () => {
    assertArrayClose(sdk.transform.resize(imgF64, [10, 12], { order: 1, mode: 'reflect', anti_aliasing: false }), ref['transform.resize'], 'transform.resize', 1e-8);
    assertArrayClose(sdk.transform.radon(imgF64, { theta: [0.0, 45.0, 90.0], circle: false }), ref['transform.radon'], 'transform.radon', 1e-4);
    const edgeBin = new NDArray(Uint8Array.from(sobelImg.data, (v) => (v > 0.1 ? 1 : 0)), [16, 16], 'bool');
    const [hspace] = sdk.transform.hough_line(edgeBin);
    let sum = 0;
    for (let i = 0; i < hspace.size; ++i) sum += Number(hspace.data[i]);
    assert.equal(sum, ref['transform.hough_line_sum']);

    const srcPts = [[0, 0], [1, 0], [0, 1], [1, 1], [2, 1], [1, 2], [2, 2], [0.5, 0.5]];
    const dstPts = srcPts.map(([x, y]) => [x * 2 + 1, y * 2 + 3]);
    assert.equal(new sdk.transform.AffineTransform().estimate(srcPts, dstPts), true);
    assert.equal(new sdk.transform.ProjectiveTransform().estimate(srcPts, dstPts), true);
    assert.equal(new sdk.transform.EuclideanTransform().estimate([[0, 0], [1, 0], [0, 1]], [[1, 2], [2, 2], [1, 3]]), true);
    assert.equal(new sdk.transform.SimilarityTransform().estimate(srcPts, dstPts), true);
    assert.equal(new sdk.transform.PolynomialTransform().estimate(srcPts, dstPts, 2), true);
    const pwSrc = [[0, 0], [10, 0], [20, 0.3], [0.2, 10], [10.4, 9.7], [20, 10.5], [0, 20], [10.1, 20.2], [20.3, 20]];
    const pwDst = pwSrc.map(([x, y]) => [x * 1.5 + 2, y * 1.5 - 1]);
    const pw = new sdk.transform.PiecewiseAffineTransform();
    assert.equal(pw.estimate(pwSrc, pwDst), true);
    assert.ok(maxAbsDiff(pw([[10.4, 9.7]]), [10.4 * 1.5 + 2, 9.7 * 1.5 - 1]) < 1e-6);
    assert.equal(new sdk.transform.ThinPlateSplineTransform().estimate(pwSrc, pwDst), true);
    assert.ok(new sdk.transform.FundamentalMatrixTransform() instanceof sdk.transform.FundamentalMatrixTransform);
    assert.ok(new sdk.transform.EssentialMatrixTransform() instanceof sdk.transform.EssentialMatrixTransform);
  });

  // 11. restoration
  await check('restoration (denoise_tv_chambolle, denoise_bilateral)', () => {
    assertArrayClose(
      sdk.restoration.denoise_tv_chambolle(imgNoisy, { weight: 0.1, eps: 1e-4, max_num_iter: 50 }),
      ref['restoration.denoise_tv_chambolle'],
      'restoration.denoise_tv_chambolle',
      1e-3,
    );
    assertArrayClose(
      sdk.restoration.denoise_bilateral(imgNoisy, { sigma_color: 0.1, sigma_spatial: 1.5 }),
      ref['restoration.denoise_bilateral'],
      'restoration.denoise_bilateral',
      5e-3,
    );
  });

  // 12. registration
  const shiftedData = new Float64Array(16 * 16);
  for (let r = 0; r < 16; ++r) {
    for (let c = 0; c < 16; ++c) {
      const sr = (r - 2 + 16) % 16;
      const sc = (c + 3) % 16;
      shiftedData[r * 16 + c] = imgF64Data[sr * 16 + sc];
    }
  }
  const shiftedImg = new NDArray(shiftedData, [16, 16], 'float64');
  await check('registration (phase_cross_correlation, optical_flow_ilk)', () => {
    const [shift, err] = sdk.registration.phase_cross_correlation(imgF64, shiftedImg, { normalization: null });
    assert.ok(Math.abs(shift.data[0] - ref['registration.phase_cross_correlation'].shift[0]) < 1e-5);
    assert.ok(Math.abs(shift.data[1] - ref['registration.phase_cross_correlation'].shift[1]) < 1e-5);
    assert.ok(Math.abs(err - ref['registration.phase_cross_correlation'].error) < 1e-5);
    const flow = sdk.registration.optical_flow_ilk(imgF64, shiftedImg, { radius: 3 });
    assertArrayClose(flow, ref['registration.optical_flow_ilk'], 'registration.optical_flow_ilk', 1e-4);
  });

  // 13. feature (incl 5 classes)
  await check('feature (canny, corner_harris, local_binary_pattern + 5 classes)', () => {
    assertArrayClose(sdk.feature.canny(imgF64, 1.0), ref['feature.canny'], 'feature.canny', 0);
    assertArrayClose(sdk.feature.corner_harris(imgF64), ref['feature.corner_harris'], 'feature.corner_harris', 1e-6);
    assertArrayClose(sdk.feature.local_binary_pattern(imgU8, 8, 1, 'uniform'), ref['feature.local_binary_pattern'], 'feature.local_binary_pattern', 1e-6);

    const orbImg = NDArray.zeros([64, 64], 'float64');
    for (let r = 10; r < 54; ++r) for (let c = 10; c < 54; ++c) orbImg.data[r * 64 + c] = ((r ^ c) & 7) / 7.0;
    const orb = new sdk.feature.ORB({ n_keypoints: 20 });
    orb.detect_and_extract(orbImg);
    assert.ok(orb.keypoints !== null);
    const brief = new sdk.feature.BRIEF({ patch_size: 17 });
    brief.extract(orbImg, [[32, 32], [28, 36]]);
    assert.equal(brief.descriptors.shape[1], 256);
    const censure = new sdk.feature.CENSURE();
    censure.detect(orbImg);
    assert.ok(censure.keypoints !== null);
    const sift = new sdk.feature.SIFT();
    sift.detect_and_extract(orbImg);
    assert.ok(sift.keypoints !== null);
    const minimalCascade = `<?xml version="1.0"?><opencv_storage><cascade><stageType>BOOST</stageType><featureType>HAAR</featureType><height>4</height><width>4</width><stageParams><boostType>GAB</boostType><minHitRate>0.995</minHitRate><maxFalseAlarm>0.5</maxFalseAlarm><weightTrimRate>0.95</weightTrimRate><maxDepth>1</maxDepth><maxWeakCount>1</maxWeakCount></stageParams><featureParams><maxCatCount>0</maxCatCount><featSize>1</featSize><mode>ALL</mode></featureParams><stageNum>1</stageNum><stages><_><maxWeakCount>1</maxWeakCount><stageThreshold>-1.0</stageThreshold><weakClassifiers><_><internalNodes>0 -1 0 0.5</internalNodes><leafValues>-1.0 1.0</leafValues></_></weakClassifiers></_></stages><features><_><rects><_>0 0 2 2 -1.</_><_>0 0 1 1 2.</_></rects><tilted>0</tilted></_></features></cascade></opencv_storage>`;
    const casc = new sdk.feature.Cascade(minimalCascade);
    assert.equal(casc.window_height, 4);
  });

  // 14. graph (incl 5 classes)
  await check('graph (route_through_array, shortest_path + 5 classes)', () => {
    const costsData = new Float64Array(16 * 16);
    for (let i = 0; i < 16 * 16; ++i) costsData[i] = 1.0 + imgF64Data[i];
    const costs = new NDArray(costsData, [16, 16], 'float64');
    const [route, weight] = sdk.graph.route_through_array(costs, [0, 0], [15, 15], { fully_connected: true, geometric: true });
    assert.ok(Math.abs(weight - ref['graph.route_through_array'].weight) < 1e-10);
    assert.equal(route.length, ref['graph.route_through_array'].len);
    const [sp] = sdk.graph.shortest_path([[1.0, 2.0, 3.0], [2.0, 1.0, 2.0]], 1);
    let spSum = 0;
    for (let i = 0; i < sp.size; ++i) spSum += Number(sp.data[i]);
    assert.ok(Math.abs(spSum - ref['graph.shortest_path_sum']) < 1e-10);

    const mcp = new sdk.graph.MCP(costs);
    const [cumCost] = mcp.find_costs([[0, 0]]);
    assert.deepEqual(cumCost.shape, [16, 16]);
    assert.ok(new sdk.graph.MCP_Geometric(costs) instanceof sdk.graph.MCP_Geometric);
    assert.ok(new sdk.graph.MCP_Connect(costs) instanceof sdk.graph.MCP_Connect);
    assert.ok(new sdk.graph.MCP_Flexible(costs) instanceof sdk.graph.MCP_Flexible);
    const lbl = NDArray.zeros([8, 8], 'int32');
    for (let r = 0; r < 8; ++r) for (let c = 0; c < 8; ++c) lbl.data[r * 8 + c] = c < 4 ? 1 : 2;
    const rag = sdk.graph.rag_mean_color(NDArray.ones([8, 8, 3], 'float64'), lbl);
    assert.ok(rag instanceof sdk.graph.RAG);
  });

  // 15. util (incl metadata dtype_limits & 2 exception classes)
  await check('util (invert, img_as_float64, crop, dtype_limits, error classes)', () => {
    assertArrayClose(sdk.util.invert(imgU8), ref['util.invert'], 'util.invert', 0);
    assertArrayClose(sdk.util.img_as_float64(imgU8), ref['util.img_as_float64'], 'util.img_as_float64', 1e-12);
    assertArrayClose(sdk.util.crop(imgF64, [[2, 3], [1, 4]]), ref['util.crop'], 'util.crop', 1e-12);
    assert.deepEqual(sdk.util.dtype_limits(imgU8), [0, 255]);
    assert.ok(new sdk.util.FailedEstimationAccessError('test') instanceof Error);
    assert.ok(new sdk.util.PendingSkimage2Change('test') instanceof Error);
  });

  // 16. data (4 procedural/hash + all 10 offline bundled assets)
  await check('data (checkerboard, shepp_logan_phantom, binary_blobs, file_hash + 10 bundled assets)', async () => {
    assertArrayClose(sdk.data.checkerboard(), ref['data.checkerboard'], 'data.checkerboard', 0);
    const slp = sdk.data.shepp_logan_phantom();
    const slpCorner = new Float64Array(32 * 32);
    for (let r = 0; r < 32; ++r) for (let c = 0; c < 32; ++c) slpCorner[r * 32 + c] = Number(slp.data[r * 400 + c]);
    assert.ok(maxAbsDiff(new NDArray(slpCorner, [32, 32], 'float64'), ref['data.shepp_logan_phantom'].data) < 1e-10);
    assert.equal(sdk.data.binary_blobs({ length: 32, n_dim: 2, rng: 7 }).dtype, 'bool');
    assert.equal(sdk.data.file_hash(path.join(__dirname, '..', 'dist', 'assets', 'camera.gray')).length, 64);

    const cam = await sdk.data.camera();
    assert.deepEqual(cam.shape, [512, 512]);
    const camCorner = new Float64Array(16 * 16);
    for (let r = 0; r < 16; ++r) for (let c = 0; c < 16; ++c) camCorner[r * 16 + c] = Number(cam.data[r * 512 + c]);
    assert.equal(maxAbsDiff(new NDArray(camCorner, [16, 16], 'float64'), ref['data.camera_corner'].data), 0);

    for (const [name, expShape] of [
      ['brick', [512, 512]],
      ['cat', [300, 451, 3]],
      ['chelsea', [300, 451, 3]],
      ['clock', [300, 400]],
      ['coffee', [400, 600, 3]],
      ['grass', [512, 512]],
      ['gravel', [512, 512]],
      ['horse', [328, 400]],
      ['text', [172, 448]],
    ]) {
      const ds = await sdk.data[name]();
      assert.deepEqual(ds.shape, expShape, `data.${name} shape mismatch`);
    }
  });

  // 17. io (Netpbm P5 + BMP roundtrip, push/pop, ImageCollection, MultiImage)
  await check('io (imsave/imread Netpbm+BMP roundtrip, push/pop, classes)', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'slimcv-wasm-io-'));
    try {
      const pgmPath = path.join(tmpDir, 'test.pgm');
      sdk.io.imsave(pgmPath, imgU8);
      const readBack = sdk.io.imread(pgmPath);
      assert.deepEqual(readBack.shape, [16, 16]);
      assert.equal(maxAbsDiff(readBack, Array.from(imgU8Data)), 0);

      const bmpPath = path.join(tmpDir, 'test.bmp');
      sdk.io.imsave(bmpPath, rgbU8);
      const readRgb = sdk.io.imread(bmpPath);
      assert.deepEqual(readRgb.shape, [16, 16, 3]);
      assert.equal(maxAbsDiff(readRgb, Array.from(rgbU8Data)), 0);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
    sdk.io.push(imgU8);
    assert.deepEqual(sdk.io.pop().shape, [16, 16]);
    assert.ok(new sdk.io.ImageCollection([imgU8]) instanceof sdk.io.ImageCollection);
    assert.ok(new sdk.io.MultiImage([imgU8]) instanceof sdk.io.MultiImage);
  });

  // 18. future (TrainableSegmenter, fit_segmenter, predict_segmenter)
  await check('future (TrainableSegmenter, fit_segmenter, predict_segmenter)', () => {
    const trainImg = NDArray.zeros([16, 16], 'float64');
    const trainLabels = NDArray.zeros([16, 16], 'uint8');
    for (let r = 0; r < 16; ++r) {
      for (let c = 0; c < 16; ++c) {
        trainImg.data[r * 16 + c] = c < 8 ? 0.1 : 0.9;
      }
    }
    trainLabels.data[2 * 16 + 2] = 1;
    trainLabels.data[4 * 16 + 3] = 1;
    trainLabels.data[2 * 16 + 12] = 2;
    trainLabels.data[4 * 16 + 13] = 2;
    const seg = new sdk.future.TrainableSegmenter();
    seg.fit(trainImg, trainLabels);
    const pred = seg.predict(trainImg);
    assert.deepEqual(pred.shape, [16, 16]);
  });

  // 19. Multi-threaded pthreads parity (1 thread vs 4 threads on 600x600 > parallel_min)
  await check('pthreads 1t vs 4t parity on 600x600 (rgb2gray, gaussian, sobel, adjust_gamma)', () => {
    const H = 600, W = 600;
    const bigRgb = new Uint8Array(H * W * 3);
    const bigF64 = new Float64Array(H * W);
    for (let i = 0; i < H * W; ++i) {
      bigRgb[3 * i] = (i * 19) & 255;
      bigRgb[3 * i + 1] = (i * 53) & 255;
      bigRgb[3 * i + 2] = (i * 97) & 255;
      bigF64[i] = ((i * 37) % 256) / 255.0;
    }
    const bigRgbArr = new NDArray(bigRgb, [H, W, 3], 'uint8');
    const bigF64Arr = new NDArray(bigF64, [H, W], 'float64');

    sdk.setNumThreads(1);
    const g1 = sdk.color.rgb2gray(bigRgbArr);
    const b1 = sdk.filters.gaussian(bigF64Arr, 1.5, 'reflect');
    const s1 = sdk.filters.sobel(bigF64Arr);
    const e1 = sdk.exposure.adjust_gamma(bigF64Arr, 1.4, 1.0);

    const beforeDispatches = sdk.parallelDispatchCount();
    sdk.setNumThreads(4);
    assert.equal(sdk.getNumThreads(), 4);
    const g4 = sdk.color.rgb2gray(bigRgbArr);
    const b4 = sdk.filters.gaussian(bigF64Arr, 1.5, 'reflect');
    const s4 = sdk.filters.sobel(bigF64Arr);
    const e4 = sdk.exposure.adjust_gamma(bigF64Arr, 1.4, 1.0);
    const afterDispatches = sdk.parallelDispatchCount();

    assert.equal(sdk.poolWorkersActive(), 3, `Expected 3 pool workers active, got ${sdk.poolWorkersActive()}`);
    assert.ok(afterDispatches > beforeDispatches, `Expected parallelDispatchCount to increase (${beforeDispatches} -> ${afterDispatches})`);
    assert.equal(maxAbsDiff(g4, Array.from(g1.data)), 0, 'rgb2gray 1t vs 4t mismatch');
    assert.ok(maxAbsDiff(b4, Array.from(b1.data)) <= 1e-15, 'gaussian 1t vs 4t mismatch');
    assert.equal(maxAbsDiff(s4, Array.from(s1.data)), 0, 'sobel 1t vs 4t mismatch');
    assert.equal(maxAbsDiff(e4, Array.from(e1.data)), 0, 'adjust_gamma 1t vs 4t mismatch');
  });

  console.log(`WASM_TESTS_SUMMARY passed=${passed} failed=${failures.length} workers=${sdk.poolWorkersActive()} dispatches=${sdk.parallelDispatchCount()}`);
  if (failures.length > 0) {
    console.error('FAILURES:\n' + failures.join('\n'));
    process.exitCode = 1;
  } else {
    console.log(`ALL_WASM_TESTS_PASSED checks=${passed} workers=${sdk.poolWorkersActive()} dispatches=${sdk.parallelDispatchCount()}`);
  }
} finally {
  await sdk.destroy();
}
