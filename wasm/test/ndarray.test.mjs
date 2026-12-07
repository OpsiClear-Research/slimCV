import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { registerHooks, stripTypeScriptTypes } from 'node:module';
import test from 'node:test';

// Load the two SDK sources in memory so these tests also run before emcc or npm ci.
const ndarrayUrl = new URL('../ts/ndarray.ts', import.meta.url).href;
const typesUrl = new URL('./types.ts', ndarrayUrl).href;
const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    return nextResolve(context.parentURL === ndarrayUrl && specifier === './types.js' ? typesUrl : specifier, context);
  },
  load(url, context, nextLoad) {
    if (url !== ndarrayUrl && url !== typesUrl) return nextLoad(url, context);
    const ts = readFileSync(new URL(url), 'utf8');
    return { format: 'module', source: stripTypeScriptTypes(ts, { mode: 'transform' }), shortCircuit: true };
  },
});
const { NDArray, withInputBuffer, releaseScratchArena } = await import(ndarrayUrl);
hooks.deregister();

const realTypes = [
  ['bool', Uint8Array], ['uint8', Uint8Array], ['int8', Int8Array],
  ['uint16', Uint16Array], ['int16', Int16Array], ['uint32', Uint32Array], ['int32', Int32Array],
  ['uint64', BigUint64Array], ['int64', BigInt64Array], ['float32', Float32Array], ['float64', Float64Array],
];
const complexTypes = [['complex64', Float32Array], ['complex128', Float64Array]];

for (const [complex, ComplexArray] of complexTypes) {
  test(`astype converts each real dtype to and from ${complex}`, () => {
    const source = new NDArray(ComplexArray.of(3.75, -30, 0, 7, -2.5, 0, 0, 0), [2, 2], complex);
    for (const [dtype, RealArray] of realTypes) {
      const bigint = RealArray === BigInt64Array || RealArray === BigUint64Array;
      const values = dtype === 'bool' ? [1, 0, 0, 1] : [2, 0, 7, 4];
      const real = new NDArray(RealArray.from(bigint ? values.map(BigInt) : values), [2, 2], dtype);
      const toComplex = real.astype(complex);
      assert.equal(toComplex.dtype, complex);
      assert.deepEqual(toComplex.shape, [2, 2]);
      assert.deepEqual(toComplex.data, ComplexArray.from(values.flatMap(v => [v, 0])), dtype);

      const expected = dtype === 'bool' ? [1, 1, 1, 0] : bigint ? [3n, 0n, -2n, 0n] : [3.75, 0, -2.5, 0];
      const toReal = source.astype(dtype);
      assert.equal(toReal.dtype, dtype);
      assert.deepEqual(toReal.shape, [2, 2]);
      assert.deepEqual(toReal.data, RealArray.from(expected), dtype);
    }
  });
}

test('complex casts convert every lane at the destination precision', () => {
  const wide = new NDArray(Float64Array.of(Math.PI, -1 / 3, -0, 0.125, 9.5, -12.25), [3], 'complex128');
  const narrow = wide.astype('complex64');
  assert.equal(narrow.dtype, 'complex64');
  assert.deepEqual(narrow.data, Float32Array.from(wide.data));
  const widened = narrow.astype('complex128');
  assert.equal(widened.dtype, 'complex128');
  assert.deepEqual(widened.data, Float64Array.from(narrow.data));
  for (const arr of [wide, narrow]) {
    const copy = arr.astype(arr.dtype);
    assert.deepEqual(copy.data, arr.data);
    assert.notEqual(copy.data.buffer, arr.data.buffer);
  }
});

test('transpose normalizes negative axes and requires a complete permutation', () => {
  const arr = new NDArray(Int32Array.of(1, 2, 3, 4, 5, 6), [2, 3], 'int32');
  const transposed = arr.transpose([-1, -2]);
  assert.deepEqual(transposed.shape, [3, 2]);
  assert.deepEqual(transposed.data, Int32Array.of(1, 4, 2, 5, 3, 6));
  assert.deepEqual(arr.transpose([-2, 1]).data, arr.data);
  for (const axes of [[0, 0], [0, -2], [-1, 1]]) {
    assert.throws(() => arr.transpose(axes), /repeated axis/);
  }
  for (const axes of [[-3, 0], [0, 2], [0, 0.5], [-1 + Number.EPSILON / 2, 0], [NaN, 0]]) {
    assert.throws(() => arr.transpose(axes), /out of bounds/);
  }
  for (const axes of [[0], [0, 1, 2]]) {
    assert.throws(() => arr.transpose(axes), /axes length/);
  }
});

for (const useArena of [true, false]) {
  test(`shape-vector failures release ${useArena ? 'scratch space' : 'fallback heap allocations'}`, () => {
    const allocations = new Set();
    const vectors = new Set();
    const failure = new Error('shape vector allocation failed');
    let failAt;
    let nextPtr = 16;
    const mod = {
      // The smaller heap refuses the arena and can still allocate each input.
      HEAPU8: new Uint8Array(useArena ? 9 * 1024 * 1024 : 1024),
      _malloc(bytes) {
        if (nextPtr + bytes > this.HEAPU8.length) return 0;
        const ptr = nextPtr;
        nextPtr += bytes;
        allocations.add(ptr);
        return ptr;
      },
      _free(ptr) { assert.ok(allocations.delete(ptr)); },
      VectorDouble: class {
        constructor() {
          if (failAt === 'constructor') throw failure;
          vectors.add(this);
        }
        push_back() { if (failAt === 'push_back') throw failure; }
        delete() { assert.ok(vectors.delete(this)); }
      },
    };
    const vector = new NDArray(Uint8Array.of(3, 4), [2], 'uint8');
    const matrix = vector.reshape(1, 2);
    try {
      withInputBuffer(mod, vector, outerPtr => {
        const baseline = withInputBuffer(mod, vector, ptr => ptr);
        const liveAllocations = new Set(allocations);
        const liveVectors = new Set(vectors);
        for (failAt of ['constructor', 'push_back', 'constructor', 'push_back']) {
          assert.throws(() => withInputBuffer(mod, matrix, () => assert.fail('unexpected callback')), err => err === failure);
          assert.deepEqual(allocations, liveAllocations);
          assert.deepEqual(vectors, liveVectors);
        }
        failAt = undefined;
        withInputBuffer(mod, matrix, ptr => {
          if (useArena) assert.equal(ptr, baseline);
          assert.notEqual(ptr, outerPtr);
          assert.deepEqual(mod.HEAPU8.slice(ptr, ptr + 2), matrix.data);
        });
      });
    } finally {
      releaseScratchArena(mod);
    }
    assert.equal(allocations.size, 0);
    assert.equal(vectors.size, 0);
  });
}
