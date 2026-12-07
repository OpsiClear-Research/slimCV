#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WASM_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$WASM_DIR/.." && pwd)"
BUILD_DIR="${SLIMCV_WASM_BUILD_DIR:-$HOME/slimcv-wasm-build}"

if [ -z "${EMSDK:-}" ]; then
  if [ -f "$HOME/emsdk/emsdk_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/emsdk/emsdk_env.sh" >/dev/null
  else
    echo "Error: EMSDK not found at $HOME/emsdk/emsdk_env.sh" >&2
    exit 1
  fi
fi

emcc --version | head -n 1
node --version
WASM_OPT_BIN=""
if [ -n "${EMSDK:-}" ] && [ -x "$EMSDK/upstream/bin/wasm-opt" ]; then
  WASM_OPT_BIN="$EMSDK/upstream/bin/wasm-opt"
elif [ -x "$HOME/emsdk/upstream/bin/wasm-opt" ]; then
  WASM_OPT_BIN="$HOME/emsdk/upstream/bin/wasm-opt"
elif command -v wasm-opt >/dev/null 2>&1; then
  WASM_OPT_BIN="$(command -v wasm-opt)"
fi

if [ -n "$WASM_OPT_BIN" ]; then
  "$WASM_OPT_BIN" --version
fi

emcmake cmake -S "$WASM_DIR" -B "$BUILD_DIR" -G Ninja
cmake --build "$BUILD_DIR" -j"$(nproc)"

mkdir -p "$WASM_DIR/dist/assets" "$WASM_DIR/dist/licenses"
cp -f "$BUILD_DIR/slimcv.mjs" "$WASM_DIR/dist/"

if [ -n "$WASM_OPT_BIN" ]; then
  WASM_OPT_TMP="$BUILD_DIR/slimcv.opt.wasm"
  if "$WASM_OPT_BIN" -O3 \
    --enable-simd \
    --enable-threads \
    --enable-bulk-memory \
    --enable-exception-handling \
    --enable-nontrapping-float-to-int \
    --enable-sign-ext \
    --enable-mutable-globals \
    "$BUILD_DIR/slimcv.wasm" -o "$WASM_OPT_TMP"; then
    cp -f "$WASM_OPT_TMP" "$WASM_DIR/dist/slimcv.wasm"
    rm -f "$WASM_OPT_TMP"
  else
    echo "Warning: wasm-opt -O3 failed; using unoptimized slimcv.wasm" >&2
    rm -f "$WASM_OPT_TMP"
    cp -f "$BUILD_DIR/slimcv.wasm" "$WASM_DIR/dist/"
  fi
else
  cp -f "$BUILD_DIR/slimcv.wasm" "$WASM_DIR/dist/"
fi
if compgen -G "$BUILD_DIR/slimcv*.worker.*" >/dev/null; then
  cp -f "$BUILD_DIR"/slimcv*.worker.* "$WASM_DIR/dist/"
fi

# Bundle local raw sample data assets from python/slimcv/_data_assets/ without duplicating them as source edits
if [ -d "$REPO_DIR/python/slimcv/_data_assets" ]; then
  cp -f "$REPO_DIR/python/slimcv/_data_assets/"* "$WASM_DIR/dist/assets/"
fi
cp -f "$REPO_DIR/LICENSE" "$REPO_DIR/third_party/"*-LICENSE.txt "$WASM_DIR/dist/licenses/"
cp -f "$REPO_DIR/third_party/pocketfft/LICENSE.md" "$WASM_DIR/dist/licenses/pocketfft-LICENSE.md"

cd "$WASM_DIR"
rm -rf "$WASM_DIR/dist/modules" "$WASM_DIR/dist/"*.map "$WASM_DIR/dist/ndarray.js" "$WASM_DIR/dist/types.js"
if [ -x "./node_modules/.bin/tsc" ]; then
  ./node_modules/.bin/tsc -p tsconfig.json --emitDeclarationOnly
elif command -v tsc >/dev/null 2>&1; then
  tsc -p tsconfig.json --emitDeclarationOnly
else
  npx tsc -p tsconfig.json --emitDeclarationOnly
fi
node "$WASM_DIR/scripts/bundle.mjs"

echo "WASM_SDK_BUILD_COMPLETE: $WASM_DIR/dist"
ls -lh "$WASM_DIR/dist/slimcv.mjs" "$WASM_DIR/dist/slimcv.wasm" "$WASM_DIR/dist/index.js" "$WASM_DIR/dist/index.d.ts"
