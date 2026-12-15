import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { initSlimCV } from '../dist/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..', '..');
const apiJsonPath = path.join(repoRoot, 'spec', 'api.json');
const extJsonPath = path.join(repoRoot, 'spec', 'extensions.json');
const apiSpec = JSON.parse(fs.readFileSync(apiJsonPath, 'utf8'));
const extSpec = JSON.parse(fs.readFileSync(extJsonPath, 'utf8'));

const sdk = await initSlimCV();
const missing = [];
const kindMismatch = [];

try {
  const allEntries = [
    ...apiSpec.entries,
    ...extSpec.entries.filter((e) => e.wasm_supported === true),
  ];
  for (const entry of allEntries) {
    const dotted = entry.api;
    const parts = dotted.split('.');
    let cur = sdk;
    let found = true;
    for (const part of parts) {
      if (cur == null || !(part in cur)) {
        found = false;
        break;
      }
      cur = cur[part];
    }
    if (!found || cur === undefined) {
      missing.push(dotted);
      continue;
    }
    if (typeof cur !== 'function') {
      kindMismatch.push({ api: dotted, expected: entry.kind, actualType: typeof cur });
      continue;
    }
    if (entry.kind === 'class') {
      // JS classes have non-writable prototype methods or callable constructor
      if (!cur.prototype && dotted !== 'measure.RansacModelProtocol') {
        kindMismatch.push({ api: dotted, expected: 'class', actualType: 'arrow-or-non-constructible' });
      }
    }
  }

  console.log(`VERIFIED ${allEntries.length - missing.length}/${allEntries.length} APIs (missing=${missing.length}, kind_mismatch=${kindMismatch.length})`);
  if (missing.length > 0) {
    console.error('MISSING_APIS:', missing);
  }
  if (kindMismatch.length > 0) {
    console.error('KIND_MISMATCH:', kindMismatch);
  }
  assert.equal(missing.length, 0, `Missing APIs: ${missing.join(', ')}`);
  assert.equal(kindMismatch.length, 0, `Kind mismatches: ${JSON.stringify(kindMismatch)}`);
} finally {
  await sdk.destroy();
}
