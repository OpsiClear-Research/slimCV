# SlimCV

SlimCV is a C++20 image processing library with runtime-dispatched AVX2 SIMD on x86 and OpenMP parallelism. It provides lean nanobind bindings (`import slimcv`), a CMake C++ SDK (`slimcv::slimcv`), and a WebAssembly SDK (`@slimcv/wasm`) with SIMD128 and pthreads.

## Quick Start

### Python

```sh
pip install .
```

The lean wheel defaults to `SLIMCV_INSTALL_SDK=OFF`. Use `pip install ".[compat]"` to install the optional `scikit-image==0.26.0` fallback. For strict native execution, disable fallback in your process.

```python
import slimcv

slimcv.set_fallback_enabled(False)
```

### C++20

Replace `<prefix>` with your SDK installation directory.

```sh
cmake -S . -B build -DSLIMCV_INSTALL_SDK=ON && cmake --build build --config Release && cmake --install build --config Release --prefix <prefix>
```

Set `CMAKE_PREFIX_PATH` to the install prefix when configuring your consumer project.

```cmake
find_package(slimcv CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE slimcv::slimcv)
```

### WebAssembly

With Emscripten, CMake, Ninja, and Node.js available, build the package from the repository root.

```sh
cd wasm && npm ci && bash scripts/build.sh
```

```js
import { initSlimCV } from "@slimcv/wasm";

const slimcv = await initSlimCV();
```

Browser deployments need cross-origin isolation for pthreads.

## API Surface

- [API inventory](spec/api.json) tracks 477 public APIs from `scikit-image==0.26.0`. Parity applies to verified input and option combinations for each implementation. Native support varies by entry point and backend.
- Tier 1 native C++ SDK modules include `windowed_resample` for resampling, `pixel_ops` for pixel operations, and `image_layout_stats` for image layout and statistics.
- The [OpenCV and MATLAB candidate catalog](docs/OPENCV_MATLAB_CANDIDATES.md) describes 25 operators for future development.

## Verified v0.1.0 Footprint & Benchmarks

(pending Stage 2-3 verification)
