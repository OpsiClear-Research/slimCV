import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { initSlimCV, NDArray } from '../dist/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.join(__dirname, '..', 'dist');

const BASELINE = {
  WASM_BYTES: 7471467,
  MJS_BYTES: 173823,
  INVOKE_FUNCS_IN_MJS: 161,
  INIT_MS: 108.7,
  workloads: {
    small64_rgb2gray: 0.026,
    small64_invert: 0.013,
    small64_sobel: 0.041,
    '256_rgb2gray_u8': 0.311,
    '256_rgb2lab': 6.961,
    '256_deltaE_ciede2000': 15.335,
    '256_adjust_gamma': 0.985,
    '256_match_histograms': 3.960,
    '256_gaussian': 2.734,
    '256_sobel': 0.352,
    '256_median': 0.998,
    '256_rank_median': 2.079,
    '256_binary_erosion': 0.687,
    '256_skeletonize': 0.354,
    '256_label': 0.160,
    '256_regionprops': 0.224,
    '256_ssim': 1.304,
    '256_watershed': 2.180,
    '256_slic': 20.000,
    '256_felzenszwalb': 25.002,
    '256_resize': 0.826,
    '256_radon': 109.214,
    '256_tv_chambolle': 31.326,
    '256_bilateral': 18.556,
    '256_phase_xcorr': 1.823,
    '256_optical_flow_ilk': 22.317,
    '256_canny': 1.960,
    '256_corner_harris': 6.601,
    '256_lbp': 1.447,
    '128_route_through_array': 1.086,
    '256_transpose_js': 0.687,
    '512_rgb2gray_1t': 1.155,
    '512_gaussian_1t': 10.986,
    '512_sobel_1t': 2.353,
    '512_rgb2gray_4t': 0.829,
    '512_gaussian_4t': 3.735,
    '512_sobel_4t': 1.547,
  },
};

function parseArgs(argv) {
  let jsonStdout = false;
  let jsonPath = null;
  for (let i = 0; i < argv.length; ++i) {
    const arg = argv[i];
    if (arg === '--json') {
      const next = argv[i + 1];
      if (next && !next.startsWith('-')) {
        jsonPath = next;
        ++i;
      } else {
        jsonStdout = true;
      }
    } else if (arg.startsWith('--json=')) {
      jsonPath = arg.slice('--json='.length);
    } else if (!arg.startsWith('-') && jsonPath === null) {
      jsonPath = arg;
    }
  }
  return { jsonStdout, jsonPath };
}

function makeImgs(N) {
  const n = N * N;
  const u8Buf = new Uint8Array(n);
  const f64Buf = new Float64Array(n);
  const rgbU8Buf = new Uint8Array(n * 3);
  const rgbF64Buf = new Float64Array(n * 3);
  const binBuf = new Uint8Array(n);
  const lo = N / 4;
  const hi = (3 * N) / 4;
  for (let i = 0; i < n; ++i) {
    const v = (i * 37 + 11) & 255;
    u8Buf[i] = v;
    f64Buf[i] = v / 255.0;
    const r = v;
    const g = (v * 3) & 255;
    const b = (v * 7) & 255;
    rgbU8Buf[3 * i] = r;
    rgbU8Buf[3 * i + 1] = g;
    rgbU8Buf[3 * i + 2] = b;
    rgbF64Buf[3 * i] = r / 255.0;
    rgbF64Buf[3 * i + 1] = g / 255.0;
    rgbF64Buf[3 * i + 2] = b / 255.0;
    const c = i % N;
    const row = Math.floor(i / N);
    binBuf[i] = c > lo && c < hi && row > lo && row < hi ? 1 : 0;
  }
  return {
    u8: new NDArray(u8Buf, [N, N], 'uint8'),
    f64: new NDArray(f64Buf, [N, N], 'float64'),
    rgbU8: new NDArray(rgbU8Buf, [N, N, 3], 'uint8'),
    rgbF64: new NDArray(rgbF64Buf, [N, N, 3], 'float64'),
    bin: new NDArray(binBuf, [N, N], 'bool'),
  };
}

function bench(name, iters, fn, warmup = 2) {
  for (let i = 0; i < warmup; ++i) fn();
  const times = new Array(iters);
  for (let i = 0; i < iters; ++i) {
    const t0 = performance.now();
    fn();
    times[i] = performance.now() - t0;
  }
  times.sort((a, b) => a - b);
  const mid = Math.floor(iters / 2);
  const median = iters % 2 === 1 ? times[mid] : 0.5 * (times[mid - 1] + times[mid]);
  return { name, iters, medianMs: median, minMs: times[0], maxMs: times[iters - 1] };
}

const { jsonStdout, jsonPath } = parseArgs(process.argv.slice(2));

const wasmPath = path.join(distDir, 'slimcv.wasm');
const mjsPath = path.join(distDir, 'slimcv.mjs');
const WASM_BYTES = fs.statSync(wasmPath).size;
const mjsText = fs.readFileSync(mjsPath, 'utf8');
const MJS_BYTES = Buffer.byteLength(mjsText, 'utf8');
const INVOKE_FUNCS_IN_MJS = (mjsText.match(/\bfunction invoke_/g) || []).length;

const tInit0 = performance.now();
const sdk = await initSlimCV();
const INIT_MS = performance.now() - tInit0;

const results = [];
try {
  sdk.setNumThreads(1);

  const s64 = makeImgs(64);
  const s256 = makeImgs(256);
  const s512 = makeImgs(512);
  const d3 = sdk.morphology.disk(3);
  const d1 = sdk.morphology.disk(1);

  const markers256 = NDArray.zeros([256, 256], 'int32');
  markers256.data[10 * 256 + 10] = 1;
  markers256.data[200 * 256 + 200] = 2;

  const sob256 = sdk.filters.sobel(s256.f64);
  const lab256 = sdk.color.rgb2lab(s256.rgbF64);
  const lbl256 = sdk.measure.label(s256.bin);
  const costs128 = makeImgs(128).f64;
  for (let i = 0; i < costs128.data.length; ++i) costs128.data[i] += 1.0;

  results.push(bench('small64_rgb2gray', 50, () => sdk.color.rgb2gray(s64.rgbU8)));
  results.push(bench('small64_invert', 50, () => sdk.util.invert(s64.u8)));
  results.push(bench('small64_sobel', 50, () => sdk.filters.sobel(s64.f64)));

  results.push(bench('256_rgb2gray_u8', 15, () => sdk.color.rgb2gray(s256.rgbU8)));
  results.push(bench('256_rgb2lab', 15, () => sdk.color.rgb2lab(s256.rgbF64)));
  results.push(bench('256_deltaE_ciede2000', 15, () => sdk.color.deltaE_ciede2000(lab256, lab256)));
  results.push(bench('256_adjust_gamma', 15, () => sdk.exposure.adjust_gamma(s256.f64, 1.5, 1.0)));
  results.push(bench('256_match_histograms', 15, () => sdk.exposure.match_histograms(s256.f64, s256.f64)));
  results.push(bench('256_gaussian', 15, () => sdk.filters.gaussian(s256.f64, 2.0, 'reflect')));
  results.push(bench('256_sobel', 15, () => sdk.filters.sobel(s256.f64)));
  results.push(bench('256_median', 15, () => sdk.filters.median(s256.u8, d1)));
  results.push(bench('256_rank_median', 15, () => sdk.filters.rank.median(s256.u8, d3)));
  results.push(bench('256_binary_erosion', 15, () => sdk.morphology.binary_erosion(s256.bin, d3)));
  results.push(bench('256_skeletonize', 15, () => sdk.morphology.skeletonize(s256.bin)));
  results.push(bench('256_label', 15, () => sdk.measure.label(s256.bin)));
  results.push(bench('256_regionprops', 15, () => sdk.measure.regionprops(lbl256, s256.f64)));
  results.push(bench('256_ssim', 15, () => sdk.metrics.structural_similarity(s256.f64, s256.f64, { data_range: 1.0 })));
  results.push(bench('256_watershed', 15, () => sdk.segmentation.watershed(sob256, markers256)));
  results.push(bench('256_slic', 5, () => sdk.segmentation.slic(s256.rgbF64, 64, 10.0)));
  results.push(bench('256_felzenszwalb', 5, () => sdk.segmentation.felzenszwalb(s256.rgbF64, 100, 0.5, 20)));
  results.push(bench('256_resize', 15, () => sdk.transform.resize(s256.f64, [180, 180], { order: 1, anti_aliasing: false })));
  results.push(bench('256_radon', 5, () => sdk.transform.radon(s256.f64, { circle: false })));
  results.push(bench('256_tv_chambolle', 5, () => sdk.restoration.denoise_tv_chambolle(s256.f64, { weight: 0.1, max_num_iter: 30 })));
  results.push(bench('256_bilateral', 5, () => sdk.restoration.denoise_bilateral(s256.f64, { sigma_color: 0.1, sigma_spatial: 1.5 })));
  results.push(bench('256_phase_xcorr', 15, () => sdk.registration.phase_cross_correlation(s256.f64, s256.f64)));
  results.push(bench('256_optical_flow_ilk', 5, () => sdk.registration.optical_flow_ilk(s256.f64, s256.f64, { radius: 5 })));
  results.push(bench('256_canny', 15, () => sdk.feature.canny(s256.f64, 1.0)));
  results.push(bench('256_corner_harris', 15, () => sdk.feature.corner_harris(s256.f64)));
  results.push(bench('256_lbp', 15, () => sdk.feature.local_binary_pattern(s256.u8, 8, 1, 'uniform')));
  results.push(bench('128_route_through_array', 15, () => sdk.graph.route_through_array(costs128, [0, 0], [127, 127])));
  results.push(bench('256_transpose_js', 15, () => s256.f64.transpose()));

  sdk.setNumThreads(1);
  results.push(bench('512_rgb2gray_1t', 15, () => sdk.color.rgb2gray(s512.rgbU8)));
  results.push(bench('512_gaussian_1t', 15, () => sdk.filters.gaussian(s512.f64, 2.0, 'reflect')));
  results.push(bench('512_sobel_1t', 15, () => sdk.filters.sobel(s512.f64)));

  sdk.setNumThreads(4);
  results.push(bench('512_rgb2gray_4t', 15, () => sdk.color.rgb2gray(s512.rgbU8)));
  results.push(bench('512_gaussian_4t', 15, () => sdk.filters.gaussian(s512.f64, 2.0, 'reflect')));
  results.push(bench('512_sobel_4t', 15, () => sdk.filters.sobel(s512.f64)));
  sdk.setNumThreads(1);
} finally {
  await sdk.destroy();
}

let logSpeedupSum = 0;
let baseTotalMs = 0;
let curTotalMs = 0;
const enriched = results.map((r) => {
  const baseMs = BASELINE.workloads[r.name];
  const speedup = baseMs / r.medianMs;
  logSpeedupSum += Math.log(speedup);
  baseTotalMs += baseMs;
  curTotalMs += r.medianMs;
  return { ...r, baselineMs: baseMs, speedup };
});
const geomeanSpeedup = Math.exp(logSpeedupSum / enriched.length);

const payload = {
  nodeVersion: process.version,
  artifacts: {
    WASM_BYTES,
    MJS_BYTES,
    INVOKE_FUNCS_IN_MJS,
    INIT_MS: Number(INIT_MS.toFixed(3)),
    baseline: {
      WASM_BYTES: BASELINE.WASM_BYTES,
      MJS_BYTES: BASELINE.MJS_BYTES,
      INVOKE_FUNCS_IN_MJS: BASELINE.INVOKE_FUNCS_IN_MJS,
      INIT_MS: BASELINE.INIT_MS,
    },
  },
  summary: {
    workloads: enriched.length,
    geomeanSpeedup: Number(geomeanSpeedup.toFixed(3)),
    totalBaselineMs: Number(baseTotalMs.toFixed(3)),
    totalCurrentMs: Number(curTotalMs.toFixed(3)),
    aggregateSpeedup: Number((baseTotalMs / curTotalMs).toFixed(3)),
  },
  workloads: Object.fromEntries(
    enriched.map((r) => [
      r.name,
      {
        medianMs: Number(r.medianMs.toFixed(3)),
        minMs: Number(r.minMs.toFixed(3)),
        maxMs: Number(r.maxMs.toFixed(3)),
        baselineMs: r.baselineMs,
        speedup: Number(r.speedup.toFixed(2)),
        iters: r.iters,
      },
    ]),
  ),
};

if (jsonPath !== null) {
  fs.writeFileSync(jsonPath, JSON.stringify(payload, null, 2) + '\n', 'utf8');
}

if (jsonStdout) {
  console.log(JSON.stringify(payload, null, 2));
} else {
  console.log(`=== @slimcv/wasm Benchmark (${process.version}) ===`);
  console.log(
    `WASM_BYTES: ${WASM_BYTES} (base ${BASELINE.WASM_BYTES}, ${((1 - WASM_BYTES / BASELINE.WASM_BYTES) * 100).toFixed(1)}% smaller) | ` +
      `MJS_BYTES: ${MJS_BYTES} (base ${BASELINE.MJS_BYTES}) | ` +
      `INVOKE_FUNCS: ${INVOKE_FUNCS_IN_MJS} (base ${BASELINE.INVOKE_FUNCS_IN_MJS}) | ` +
      `INIT_MS: ${INIT_MS.toFixed(1)} (base ${BASELINE.INIT_MS})`,
  );
  console.log('');
  console.log('Workload                     Iters    Base(ms)    Curr(ms)   Speedup');
  console.log('--------------------------------------------------------------------');
  for (const r of enriched) {
    console.log(
      `${r.name.padEnd(28)} ${String(r.iters).padStart(5)} ${r.baselineMs.toFixed(3).padStart(11)} ` +
        `${r.medianMs.toFixed(3).padStart(11)} ${(r.speedup.toFixed(2) + 'x').padStart(9)}`,
    );
  }
  console.log('--------------------------------------------------------------------');
  console.log(
    `Summary (${enriched.length} workloads): geomean=${geomeanSpeedup.toFixed(2)}x | ` +
      `sum=${baseTotalMs.toFixed(2)}ms -> ${curTotalMs.toFixed(2)}ms (${(baseTotalMs / curTotalMs).toFixed(2)}x)`,
  );
}
