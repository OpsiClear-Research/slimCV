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

The lean C++20, nanobind, and WebAssembly source tree had **1,538 tracked files** at `c8d40ac`, the HEAD checked for this release documentation. Wave 17 source provenance is `483bf4d` (1,537 tracked files). The next commit, `c8d40ac`, added the [isolated benchmark runner](benchmarks/run_slimcv_bench.py).

### Native C++20 and installed CMake SDK

The native verification includes 10 C++20 algebraic proof suites run by `graph_algebra_proof_native`. Tier 1 native SDK modules include `windowed_resample`, `pixel_ops`, and `image_layout_stats`.

| Release toolchain | Normal dispatch | Forced scalar (`SLIMCV_DISABLE_SIMD=1`) | Installed CMake SDK consumers | Static library |
| --- | ---: | ---: | ---: | --- |
| Windows MSVC 19.44.35225.0 | 125/125 (11.17 s) | 125/125 (8.13 s) | 124/124 (7.84 s) | `slimcv.lib`, 34,036,344 B (32.46 MiB) |
| WSL Ubuntu 24.04 GCC 13.3.0 | 125/125 (7.62 s) | 125/125 (8.72 s) | 124/124 (2.19 s) | `libslimcv.a`, 18,650,436 B (17.79 MiB) |

Receipt `build/verify-receipts/t4-native-sdk.json`.

### WebAssembly SDK

The `@slimcv/wasm@0.1.0` package verified 477/477 APIs (`missing=0`, `kind_mismatch=0`). All 33/33 SIMD128+pthreads runtime tests passed, with 3 workers and 4 dispatches recorded. The packed consumer smoke test passed. The `slimcv.wasm` binary was 5,826,104 B (5.56 MiB), and the packed `.tgz` was 3,737,795 B (3.56 MiB).

Receipt `build/verify-receipts/t6-wasm.json`.

### Python wheel footprint and parity

| Windows x86_64 wheel | Archive size | Entries | SDK contents |
| --- | ---: | ---: | --- |
| `cp311` lean (`SLIMCV_INSTALL_SDK=OFF`) | 5,603,576 B (5.34 MiB) | 231 | 0 SDK libraries, 0 headers |
| `cp313` lean (`SLIMCV_INSTALL_SDK=OFF`) | 5,614,667 B (5.35 MiB) | 231 | 0 SDK libraries, 0 headers |
| `cp313` SDK (`SLIMCV_INSTALL_SDK=ON`) | 12,595,779 B (12.01 MiB) | 408 | `slimcv.lib`, 172 headers, `slimcvConfig.cmake` |

- Standalone Python 3.13 passed 3/3 tests in each mode with neither scikit-image nor SciPy installed.
- Python 3.11 (`numpy==2.4.6`) and Python 3.13 (`numpy==2.5.4`) each passed 7,139/7,139 tests in `test_api.py` and `test_slimcv_packaging.py` in each mode.
- The full curated Python 3.13 suite (154 test files) recorded 98,991 passes, 89 skips, 0 failures, and 0 errors in each mode. Normal dispatch took 375.88 s and forced scalar took 403.11 s.

Receipt `build/verify-receipts/t7-python-parity.json`.

### Isolated one-thread Wave 17 benchmark

The isolated Wave 17 run timed warmed, allocation-inclusive Python calls with one SlimCV worker on a Windows 11 x86_64 Intel64 host with 20 logical CPUs and AVX2 enabled. The reference was `scikit-image==0.26.0` with BLAS and OpenMP limited to one thread. Speedup is reference time divided by SlimCV time.

The run selected 411 native APIs and measured 396. It recorded 378 at or above 1.0x, 18 below 1.0x, 0 fallback calls, and 15 errors. The median was **3.783x**, the geometric mean **4.518x**, and the range **0.533x–792.885x**.

Receipt `build/verify-receipts/t8-benchmark-v010.json`.

The historical Wave 6 baseline reported 391 measured out of 408 native APIs, with 19 slower, a 3.494x median, and a 3.835x geometric mean. Wave 17 timed five more APIs and recorded a higher median and geometric mean across its measured set.

#### Top 10 speedups

| API | Size | Dtype | Speedup |
| --- | ---: | --- | ---: |
| `graph.rag_mean_color` | 256 | `float64` | 792.8849x |
| `segmentation.checkerboard_level_set` | 256 | `uint8` | 112.8376x |
| `morphology.thin` | 256 | `uint8` | 109.631x |
| `feature.corner_orientations` | 256 | `uint8` | 106.5814x |
| `data.checkerboard` | 256 | `float64` | 97.3787x |
| `restoration.unwrap_phase` | 256 | `float64` | 90.3335x |
| `transform.hough_ellipse` | 64 | `uint8` | 84.6753x |
| `data.shepp_logan_phantom` | 256 | `float64` | 83.824x |
| `feature.multiblock_lbp` | 256 | `uint8` | 81.4679x |
| `transform.hough_circle_peaks` | 256 | `float64` | 74.9798x |

#### All 18 cases below 1.0x

| API | Size | Dtype | Speedup |
| --- | ---: | --- | ---: |
| `util.slice_along_axes` | 256 | `float64` | 0.533x |
| `morphology.reconstruction` | 256 | `float64` | 0.6082x |
| `util.crop` | 256 | `float64` | 0.6614x |
| `util.compare_images` | 256 | `float64` | 0.6858x |
| `draw.line` | 256 | `float64` | 0.7169x |
| `measure.shannon_entropy` | 256 | `float64` | 0.7254x |
| `morphology.h_maxima` | 256 | `float64` | 0.7378x |
| `util.map_array` | 256 | `uint8` | 0.7412x |
| `util.img_as_bool` | 256 | `float64` | 0.7714x |
| `measure.regionprops` | 256 | `uint8` | 0.8115x |
| `morphology.h_minima` | 256 | `float64` | 0.8149x |
| `draw.polygon` | 256 | `float64` | 0.8348x |
| `feature.draw_multiblock_lbp` | 256 | `float64` | 0.8454x |
| `io.imread_collection_wrapper` | 256 | `float64` | 0.8813x |
| `morphology.footprint_rectangle` | 256 | `float64` | 0.9056x |
| `feature.graycomatrix` | 256 | `uint8` | 0.9653x |
| `restoration.denoise_invariant` | 256 | `float64` | 0.984x |
| `future.predict_segmenter` | 256 | `float64` | 0.9998x |

#### All 15 benchmark errors

| Benchmark error | APIs |
| --- | --- |
| Missing `matplotlib` | `draw.polygon_perimeter`, `draw.rectangle_perimeter`, `future.manual_lasso_segmentation`, `future.manual_polygon_segmentation`, `graph.show_rag`, `feature.plot_matched_features`, `filters.try_all_threshold` |
| Missing `PyWavelets` | `restoration.denoise_wavelet`, `restoration.estimate_sigma` |
| Missing `scikit-learn` | `feature.fisher_vector`, `feature.learn_gmm` |
| Missing `dask` | `util.apply_parallel` |
| Empty image stack | `io.pop` |
| Missing `_unused.key` fixture | `io.load_sift`, `io.load_surf` |

### Verification scope

Verification used one Windows x86_64 host and its WSL Ubuntu 24.04 environment. Some entry points retain NumPy or SciPy providers, and `fully_native` varies by entry point. The `.whl` and `.tgz` transport archives were discarded after verification (`archive_retained: false`).

See the [v0.1.0 Release Notes](docs/RELEASE_NOTES_v0.1.0.md).
