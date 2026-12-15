import assert from 'node:assert/strict';
import {
  NDArray,
  WebGpuPipelineExecutor,
  WebGpuUnsupportedError,
  generatePipelineOpWgsl,
  runPipelineWebGpu,
  webgpuAvailable,
} from '@slimcv/wasm';

function createMockWebGpuDevice(maxComputeWorkgroupsPerDimension = 65535) {
  let shaderCompileCount = 0;
  let pipelineCompileCount = 0;
  const dispatches = [];
  const buffers = new Set();

  function identifyOp(wgsl) {
    if (wgsl.includes('0.2125')) return 'rgb2gray';
    if (wgsl.includes('smooth_a')) return 'gradient';
    if (wgsl.includes('weights: array<f32>')) return 'gaussian';
    if (wgsl.includes('2 * params.radius + 1')) return 'boxFilter';
    if (wgsl.includes('yvv: array<f32>')) return 'iirGaussian';
    if (wgsl.includes('map_y: array<f32>')) return 'remap';
    if (wgsl.includes('hull_v: array<i32>')) return 'parabolicEnvelope';
    if (wgsl.includes('params.line_len') && wgsl.includes('sum = sum + src[idx]')) return 'integral';
    if (wgsl.includes('params.op_code')) return 'binaryPointwise';
    if (wgsl.includes('params.threshold')) return 'greater';
    if (wgsl.includes('params.mode == 1u')) return 'invert';
    if (wgsl.includes('clamp(src[i], 0.0, 1.0)')) return 'clamp';
    if (wgsl.includes('src[i] * params.value')) return 'scale';
    if (wgsl.includes('src[i] + params.value')) return 'add';
    return 'cast';
  }

  function mapBound(coord, n, refl) {
    if (n <= 1) return 0;
    if (!refl) return Math.max(0, Math.min(n - 1, coord));
    const p = 2 * n;
    let r = coord % p;
    if (r < 0) r += p;
    return r < n ? r : p - 1 - r;
  }

  function runKernel(op, bindings, workgroups) {
    const f = (b) => new Float32Array(b.raw);
    const u = (b) => new Uint32Array(b.raw);
    const i = (b) => new Int32Array(b.raw);

    if (op === 'rgb2gray') {
      const src = f(bindings[0]);
      const dst = f(bindings[1]);
      const pixels = u(bindings[2])[0];
      const scale = f(bindings[2])[1];
      for (let p = 0; p < pixels; ++p) {
        dst[p] = (src[3 * p] * 0.2125 + src[3 * p + 1] * 0.7154 + src[3 * p + 2] * 0.0721) * scale;
      }
    } else if (op === 'gradient') {
      const src = f(bindings[0]);
      const dst = f(bindings[1]);
      const [h, w] = i(bindings[2]);
      const sa = f(bindings[2])[2];
      const sb = f(bindings[2])[3];
      for (let y = 0; y < h; ++y) {
        const ym = Math.max(0, y - 1);
        const yp = Math.min(h - 1, y + 1);
        for (let x = 0; x < w; ++x) {
          const xm = Math.max(0, x - 1);
          const xp = Math.min(w - 1, x + 1);
          const dx = (src[ym * w + xp] - src[ym * w + xm]) * sa +
                     (src[y * w + xp] - src[y * w + xm]) * sb +
                     (src[yp * w + xp] - src[yp * w + xm]) * sa;
          const dy = (src[yp * w + xm] - src[ym * w + xm]) * sa +
                     (src[yp * w + x] - src[ym * w + x]) * sb +
                     (src[yp * w + xp] - src[ym * w + xp]) * sa;
          dst[y * w + x] = Math.hypot(dx, dy) / Math.SQRT2;
        }
      }
    } else if (op === 'gaussian') {
      const src = f(bindings[0]);
      const dst = f(bindings[1]);
      const weights = f(bindings[2]);
      const [h, w, axis, radius] = i(bindings[3]);
      const refl = u(bindings[3])[4] !== 0;
      const n = axis === 0 ? h : w;
      const stride = axis === 0 ? w : 1;
      for (let y = 0; y < h; ++y) {
        for (let x = 0; x < w; ++x) {
          const pos = axis === 0 ? y : x;
          const base = axis === 0 ? x : y * w;
          let sum = src[base + pos * stride] * weights[0];
          for (let k = 1; k <= radius; ++k) {
            const i0 = mapBound(pos - k, n, refl);
            const i1 = mapBound(pos + k, n, refl);
            sum += src[base + i0 * stride] * weights[k] + src[base + i1 * stride] * weights[k];
          }
          dst[y * w + x] = sum;
        }
      }
    } else if (op === 'boxFilter') {
      const src = f(bindings[0]);
      const dst = f(bindings[1]);
      const [h, w, axis, radius] = i(bindings[2]);
      const refl = u(bindings[2])[4] !== 0;
      const n = axis === 0 ? h : w;
      const stride = axis === 0 ? w : 1;
      const win = 2 * radius + 1;
      for (let y = 0; y < h; ++y) {
        for (let x = 0; x < w; ++x) {
          const pos = axis === 0 ? y : x;
          const base = axis === 0 ? x : y * w;
          let sum = 0;
          for (let k = -radius; k <= radius; ++k) {
            sum += src[base + mapBound(pos + k, n, refl) * stride];
          }
          dst[y * w + x] = sum / win;
        }
      }
    } else if (op === 'scale') {
      const src = f(bindings[0]);
      const dst = f(bindings[1]);
      const pixels = u(bindings[2])[0];
      const val = f(bindings[2])[1];
      for (let p = 0; p < pixels; ++p) dst[p] = src[p] * val;
    } else if (op === 'add') {
      const src = f(bindings[0]);
      const dst = f(bindings[1]);
      const pixels = u(bindings[2])[0];
      const val = f(bindings[2])[1];
      for (let p = 0; p < pixels; ++p) dst[p] = src[p] + val;
    } else if (op === 'clamp') {
      const src = f(bindings[0]);
      const dst = f(bindings[1]);
      const pixels = u(bindings[2])[0];
      for (let p = 0; p < pixels; ++p) dst[p] = Math.min(1, Math.max(0, src[p]));
    } else if (op === 'greater') {
      const src = f(bindings[0]);
      const dst = f(bindings[1]);
      const pixels = Math.min(u(bindings[2])[0], 256 * workgroups[0] * workgroups[1]);
      const thresh = f(bindings[2])[1];
      for (let p = 0; p < pixels; ++p) dst[p] = src[p] > thresh ? 1 : 0;
    } else if (op === 'invert') {
      const src = f(bindings[0]);
      const srcU = u(bindings[0]);
      const dst = f(bindings[1]);
      const [pixels, mode] = u(bindings[2]);
      for (let p = 0; p < pixels; ++p) {
        if (mode === 1) dst[p] = 255 - src[p];
        else if (mode === 2) dst[p] = (srcU[p] & 0x7FFFFFFF) === 0 ? 1 : 0;
        else dst[p] = 1 - src[p];
      }
    } else if (op === 'binaryPointwise') {
      const src = f(bindings[0]);
      const other = f(bindings[1]);
      const dst = f(bindings[2]);
      const [pixels, code] = u(bindings[3]);
      for (let p = 0; p < pixels; ++p) {
        const a = src[p];
        const b = other[p];
        if (code === 0) dst[p] = a - b;
        else if (code === 1) dst[p] = a * b;
        else if (code === 2) dst[p] = a / b;
        else if (code === 3) dst[p] = Number.isNaN(a) || Number.isNaN(b) ? NaN : Math.min(a, b);
        else dst[p] = Number.isNaN(a) || Number.isNaN(b) ? NaN : Math.max(a, b);
      }
    } else if (op === 'integral') {
      const src = f(bindings[0]);
      const dst = f(bindings[1]);
      const [outer, lineLen, inner] = i(bindings[2]);
      const numLines = outer * inner;
      for (let line = 0; line < numLines; ++line) {
        const base = Math.floor(line / inner) * (lineLen * inner) + (line % inner);
        let sum = 0;
        for (let q = 0; q < lineLen; ++q) {
          const idx = base + q * inner;
          sum += src[idx];
          dst[idx] = sum;
        }
      }
    } else {
      const src = f(bindings[0]);
      const dst = f(bindings[op === 'remap' ? 3 : 1]);
      dst.set(src.subarray(0, dst.length));
    }
    dispatches.push({ op, workgroups });
  }

  const device = {
    limits: { maxComputeWorkgroupsPerDimension },
    queue: {
      writeBuffer(buffer, offset, data) {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        new Uint8Array(buffer.raw, offset, bytes.byteLength).set(bytes);
      },
      submit(cmds) {
        for (const cmd of cmds) {
          for (const action of cmd) action();
        }
      },
    },
    createShaderModule({ code }) {
      shaderCompileCount++;
      return { code, op: identifyOp(code) };
    },
    createComputePipeline({ compute }) {
      pipelineCompileCount++;
      return {
        op: compute.module.op,
        getBindGroupLayout() {
          return { op: compute.module.op };
        },
      };
    },
    createBindGroup({ entries }) {
      const sorted = [...entries].sort((a, b) => a.binding - b.binding).map((e) => e.resource.buffer);
      return { buffers: sorted };
    },
    createBuffer({ size }) {
      const buf = {
        size,
        raw: new ArrayBuffer(size),
        destroyed: false,
        async mapAsync() {},
        getMappedRange(offset = 0, len = size) {
          return this.raw.slice(offset, offset + len);
        },
        unmap() {},
        destroy() {
          this.destroyed = true;
        },
      };
      buffers.add(buf);
      return buf;
    },
    createCommandEncoder() {
      const actions = [];
      return {
        beginComputePass() {
          let curPipe = null;
          let curBg = null;
          return {
            setPipeline(p) { curPipe = p; },
            setBindGroup(_idx, bg) { curBg = bg; },
            dispatchWorkgroups(x, y = 1, z = 1) {
              assert.ok([x, y, z].every(n => n >= 1 && n <= maxComputeWorkgroupsPerDimension));
              const pipe = curPipe;
              const bg = curBg;
              actions.push(() => runKernel(pipe.op, bg.buffers, [x, y, z]));
            },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          actions.push(() => {
            new Uint8Array(dst.raw, dstOff, size).set(new Uint8Array(src.raw, srcOff, size));
          });
        },
        finish() {
          return actions;
        },
      };
    },
    stats() {
      return { shaderCompileCount, pipelineCompileCount, dispatches: [...dispatches], buffers };
    },
  };

  return device;
}

function assertBalancedDelimiters(text, label) {
  let braces = 0;
  let parens = 0;
  for (const ch of text) {
    if (ch === '{') braces++;
    else if (ch === '}') braces--;
    else if (ch === '(') parens++;
    else if (ch === ')') parens--;
    assert.ok(braces >= 0, `${label}: negative brace depth`);
    assert.ok(parens >= 0, `${label}: negative paren depth`);
  }
  assert.equal(braces, 0, `${label}: unbalanced braces`);
  assert.equal(parens, 0, `${label}: unbalanced parens`);
}

// 1. Test webgpuAvailable()
{
  const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  try {
    assert.equal(typeof (await webgpuAvailable()), 'boolean');

    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: { gpu: { requestAdapter: async () => ({ name: 'mock-adapter' }) } },
    });
    assert.equal(await webgpuAvailable(), true);

    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: { gpu: { requestAdapter: async () => null } },
    });
    assert.equal(await webgpuAvailable(), false);
    assert.equal(await runPipelineWebGpu([{ op: 'clamp' }], NDArray.ones([1], 'float32')), null);
  } finally {
    if (prevNav) Object.defineProperty(globalThis, 'navigator', prevNav);
    else delete globalThis.navigator;
  }
}

// 2. Test generatePipelineOpWgsl for all 18 transform ops
{
  const dummyMap = new NDArray(new Float32Array([0, 0, 1, 1]), [2, 2], 'float32');
  const dummyOther = new NDArray(new Float32Array([1, 2, 3, 4]), [2, 2], 'float32');
  const allOps = [
    { op: 'rgb2gray' },
    { op: 'gaussian', sigma: 1.5, mode: 'reflect', truncate: 4, precision: 'fast' },
    { op: 'sobel' },
    { op: 'prewitt' },
    { op: 'scharr' },
    { op: 'float32' },
    { op: 'float64' },
    { op: 'scale', value: 2.5 },
    { op: 'add', value: -0.5 },
    { op: 'clamp' },
    { op: 'greater', threshold: 0.25 },
    { op: 'invert' },
    { op: 'boxFilter', radius: 3, mode: 'reflect' },
    { op: 'iirGaussian', sigma: 2.0, mode: 'nearest' },
    { op: 'remap', mapY: dummyMap, mapX: dummyMap, order: 1, mode: 'reflect', cval: 0 },
    { op: 'parabolicEnvelope', scale: 1.0, lower: true },
    { op: 'integral' },
    { op: 'binaryPointwise', other: dummyOther, binaryOp: 'sub' },
  ];

  for (const desc of allOps) {
    const spec = generatePipelineOpWgsl(desc);
    assert.ok(typeof spec.wgsl === 'string' && spec.wgsl.length > 50, `${desc.op}: empty wgsl`);
    assert.match(spec.wgsl, /@compute\s+@workgroup_size\(/, `${desc.op}: missing @compute @workgroup_size`);
    assert.match(spec.wgsl, /fn\s+main\(@builtin\(global_invocation_id\)/, `${desc.op}: missing main`);
    assert.ok(Number.isInteger(spec.bindings) && spec.bindings >= 3, `${desc.op}: invalid bindings`);
    assert.ok(Number.isInteger(spec.uniformBytes) && spec.uniformBytes >= 16 && spec.uniformBytes % 16 === 0,
      `${desc.op}: uniformBytes must be 16-byte aligned`);
    for (let b = 0; b < spec.bindings; ++b) {
      assert.ok(spec.wgsl.includes(`@binding(${b})`), `${desc.op}: missing @binding(${b})`);
    }
    const wg = spec.workgroups(37, 53);
    assert.equal(wg.length, 3, `${desc.op}: workgroups tuple length`);
    assert.ok(wg.every((n) => Number.isInteger(n) && n >= 1), `${desc.op}: invalid workgroup counts`);
    assertBalancedDelimiters(spec.wgsl, desc.op);
  }
}

// 3. Test WebGpuPipelineExecutor with mock device: end-to-end execution, caching, and float64 fallback
{
  const mockDevice = createMockWebGpuDevice();
  const executor = new WebGpuPipelineExecutor(mockDevice);

  // 2x2 RGB uint8 -> rgb2gray -> scale(2) -> add(0.5) -> clamp -> greater(0.99) -> invert
  const rgb = new NDArray(
    new Uint8Array([
      255, 0, 0,    0, 255, 0,
      0, 0, 255,    255, 255, 255,
    ]),
    [2, 2, 3],
    'uint8',
  );
  const stages = [
    { op: 'rgb2gray' },
    { op: 'scale', value: 2.0 },
    { op: 'add', value: 0.5 },
    { op: 'clamp' },
    { op: 'greater', threshold: 0.99 },
    { op: 'invert' },
  ];

  const out1 = await executor.run(stages, rgb);
  assert.deepEqual(out1.shape, [2, 2]);
  assert.equal(out1.dtype, 'bool');
  // Gray values: [0.2125, 0.7154, 0.0721, 1.0]
  // *2 + 0.5 clamped: [0.925, 1.0, 0.6442, 1.0]
  // > 0.99: [0, 1, 0, 1] -> invert: [1, 0, 1, 0]
  assert.deepEqual(Array.from(out1.data), [1, 0, 1, 0]);

  const countAfterFirst = executor.cachedPipelineCount;
  assert.equal(countAfterFirst, 6);

  // Second run reuses cached shaders & pipelines without recompiling
  const out2 = await executor.run(stages, rgb);
  assert.deepEqual(Array.from(out2.data), [1, 0, 1, 0]);
  assert.equal(executor.cachedPipelineCount, countAfterFirst);
  assert.equal(mockDevice.stats().shaderCompileCount, countAfterFirst);

  // Sobel + Gaussian + BoxFilter + BinaryPointwise on float32
  const img = new NDArray(new Float32Array([0, 1, 2, 3, 4, 5, 6, 7, 8]), [3, 3], 'float32');
  const other = new NDArray(new Float32Array(9).fill(1), [3, 3], 'float32');
  const outF32 = await executor.run(
    [
      { op: 'gaussian', sigma: 1, mode: 'reflect', truncate: 2, precision: 'fast' },
      { op: 'boxFilter', radius: 1, mode: 'nearest' },
      { op: 'sobel' },
      { op: 'binaryPointwise', other, binaryOp: 'mul' },
    ],
    img,
  );
  assert.equal(outF32.dtype, 'float32');
  assert.deepEqual(outF32.shape, [3, 3]);
  assert.ok(Array.from(outF32.data).every((v) => Number.isFinite(v) && v >= 0));

  // Strict float64 guard: throws in executor.run, returns null in runPipelineWebGpu
  const f64Arr = new NDArray(new Float64Array([1, 2, 3, 4]), [2, 2], 'float64');
  await assert.rejects(() => executor.run([{ op: 'scale', value: 2 }], f64Arr), /float64/);
  assert.equal(await runPipelineWebGpu([{ op: 'scale', value: 2 }], f64Arr, mockDevice), null);
  assert.equal(await runPipelineWebGpu([{ op: 'float64' }], img, mockDevice), null);
  assert.equal(await runPipelineWebGpu([{ op: 'integral' }], img, mockDevice), null);

  // Optional downcast guard allows float64 -> float32 execution
  const downcasted = await runPipelineWebGpu(
    [{ op: 'integral' }],
    new NDArray(new Float64Array([1, 1, 1, 1]), [2, 2], 'float64'),
    mockDevice,
    { allowFloat64Downcast: true },
  );
  assert.ok(downcasted instanceof NDArray);
  assert.equal(downcasted.dtype, 'float32');
  assert.deepEqual(Array.from(downcasted.data), [1, 2, 2, 4]);

  executor.dispose();
  await assert.rejects(() => executor.run([{ op: 'clamp' }], img), /disposed/i);
}

async function checkStrictGreater(executor) {
  const samples = Float32Array.of(
    -Infinity, -3.4028234663852886e38, -0.5 - 2 ** -24, -0.5, -0.5 + 2 ** -25,
    -(2 ** -149), -0, 0, 2 ** -149, 0.5 - 2 ** -25, 0.5, 0.5 + 2 ** -24,
    3.4028234663852886e38, Infinity, NaN,
  );
  const input = new NDArray(samples, [samples.length], 'float32');
  const belowHalf = 0.5 - 2 ** -54; // nextafter(0.5, 0)
  for (const threshold of [
    belowHalf, 0.5, 0.5 + 2 ** -53, -0.5 - 2 ** -53, -0.5, -belowHalf,
    -Number.MIN_VALUE, 0, Number.MIN_VALUE, -Number.MAX_VALUE, Number.MAX_VALUE, -Infinity, Infinity, NaN,
  ]) {
    const result = await executor.run([{ op: 'greater', threshold }], input);
    assert.equal(result.dtype, 'bool');
    assert.deepEqual(result.data, Uint8Array.from(samples, x => x > threshold), `threshold ${threshold}`);
  }
  const chained = await executor.run([
    { op: 'greater', threshold: belowHalf },
    { op: 'greater', threshold: 1 - 2 ** -53 },
  ], input);
  assert.deepEqual(chained.data, Uint8Array.from(samples, x => x > belowHalf));
}

{
  const device = createMockWebGpuDevice(3);
  const executor = new WebGpuPipelineExecutor(device);
  await checkStrictGreater(executor);

  // 4096² needs 65536 groups at 256 pixels/group. Exercise the same
  // boundary with a small device limit, including a partially filled row.
  const stage = { op: 'greater', threshold: 0.5 };
  const [gx, gy, gz] = generatePipelineOpWgsl(stage).workgroups(4096, 4096);
  assert.ok(gx <= 65535 && gy <= 65535 && gz === 1 && gx * gy * 256 >= 4096 ** 2);
  const data = Float32Array.from({ length: 1025 }, (_, i) => i % 2 === 0 ? 1 : 0);
  const input = new NDArray(data, [data.length], 'float32');
  const result = await executor.run([stage], input);
  assert.deepEqual(result.data, Uint8Array.from(data));
  assert.ok(device.stats().dispatches.at(-1).workgroups[1] > 1);

  const tooLarge = NDArray.ones([3 * 3 * 256 + 1], 'float32');
  await assert.rejects(() => executor.run([stage], tooLarge), WebGpuUnsupportedError);
  assert.equal(await runPipelineWebGpu([stage], tooLarge, device), null);
  executor.dispose();
}

// Exercise the generated WGSL itself when a WebGPU adapter is available.
{
  const executor = await WebGpuPipelineExecutor.create();
  if (executor) {
    try {
      await checkStrictGreater(executor);
      const image = new NDArray(Float32Array.of(-Infinity, -Infinity, 1, 2), [2, 2], 'float32');
      const upper = await executor.run([{ op: 'parabolicEnvelope', scale: 1, lower: false }], image);
      // The CPU computes the upper envelope by negating the lower one, including zero.
      assert.deepEqual(upper.data, Float32Array.of(-0, 1, 1, 2));
    } finally {
      executor.dispose();
    }
  }
}

console.log('ALL WEBGPU PIPELINE BACKEND TESTS PASSED');
