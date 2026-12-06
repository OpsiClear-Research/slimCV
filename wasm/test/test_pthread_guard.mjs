import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const tsSource = fs.readFileSync(path.join(__dirname, '..', 'ts', 'index.ts'), 'utf8');

assert.match(tsSource, /export function assertBrowserPthreadSupport\(/);
assert.match(tsSource, /export async function initSlimCV[\s\S]*assertBrowserPthreadSupport\(\)/);

// Extract and verify pure guard logic directly under Node (without requiring a DOM bundle).
const match = tsSource.match(/export function assertBrowserPthreadSupport\([\s\S]*?\n\}/);
assert.ok(match, 'assertBrowserPthreadSupport implementation missing');
const jsBody = match[0]
  .replace('export function assertBrowserPthreadSupport(env: Record<string, unknown> = globalThis as Record<string, unknown>): void {',
           'function assertBrowserPthreadSupport(env = globalThis) {');
const assertBrowserPthreadSupport = new Function(`${jsBody}; return assertBrowserPthreadSupport;`)();

// 1. Non-browser host (Node): allowed.
assertBrowserPthreadSupport({});

// 2. Cross-origin isolated browser main thread: allowed.
assertBrowserPthreadSupport({ window: {}, SharedArrayBuffer: function () {}, crossOriginIsolated: true });

// 3. Non-isolated browser main thread or missing SharedArrayBuffer: must throw clear error.
assert.throws(
  () => assertBrowserPthreadSupport({ window: {}, crossOriginIsolated: false }),
  /cross-origin isolation/i,
);
assert.throws(
  () => assertBrowserPthreadSupport({ window: {}, SharedArrayBuffer: undefined, crossOriginIsolated: true }),
  /cross-origin isolation/i,
);

// 4. WebWorker without SharedArrayBuffer / isolation: must throw clear error.
assert.throws(
  () => assertBrowserPthreadSupport({ importScripts() {}, crossOriginIsolated: false }),
  /cross-origin isolation/i,
);

console.log('test_pthread_guard: OK');
