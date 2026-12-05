import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild-wasm';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmDir = path.resolve(__dirname, '..');

try {
  await esbuild.build({
    entryPoints: [path.join(wasmDir, 'ts', 'index.ts')],
    bundle: true,
    format: 'esm',
    platform: 'neutral',
    target: ['es2022'],
    minify: true,
    external: ['./slimcv.mjs', 'node:fs', 'node:path', 'node:url', 'node:module'],
    outfile: path.join(wasmDir, 'dist', 'index.js'),
  });
} finally {
  await esbuild.stop();
}
