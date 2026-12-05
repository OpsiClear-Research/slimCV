# SlimCV v0.1.0 Release Notes

SlimCV v0.1.0 ships a C++20 image processing core, nanobind Python bindings, an installed CMake SDK, and a 477-API WebAssembly SDK with SIMD128 and pthreads. The native core uses runtime AVX2 dispatch on supported x86 hosts and defaults to one OpenMP worker. The release exercises both normal dispatch and forced scalar execution. Python wheels default to the lean configuration (`SLIMCV_INSTALL_SDK=OFF`), with NumPy 2.4 and 2.5 compatibility verified at the versions below.

## Verified builds and packaging

### Native C++20 and CMake SDK

The native verification includes 10 C++20 algebraic proof suites run by `graph_algebra_proof_native`. Tier 1 native SDK modules include `windowed_resample`, `pixel_ops`, and `image_layout_stats`.

| Release toolchain | Normal dispatch | Forced scalar (`SLIMCV_DISABLE_SIMD=1`) | Installed CMake SDK consumers | Static library |
| --- | ---: | ---: | ---: | --- |
| Windows MSVC 19.44.35225.0 | 125/125 (11.17 s) | 125/125 (8.13 s) | 124/124 (7.84 s) | `slimcv.lib`, 34,036,344 B (32.46 MiB) |
| WSL Ubuntu 24.04 GCC 13.3.0 | 125/125 (7.62 s) | 125/125 (8.72 s) | 124/124 (2.19 s) | `libslimcv.a`, 18,650,436 B (17.79 MiB) |

Receipt `build/verify-receipts/t4-native-sdk.json`.

### WebAssembly

The `@slimcv/wasm@0.1.0` package verified 477/477 APIs (`missing=0`, `kind_mismatch=0`). All 33/33 SIMD128+pthreads runtime tests passed, with 3 workers and 4 dispatches recorded. The packed consumer smoke test passed. The `slimcv.wasm` binary was 5,826,104 B (5.56 MiB), and the packed `.tgz` was 3,737,795 B (3.56 MiB).

Receipt `build/verify-receipts/t6-wasm.json`.

### Python wheels and parity

| Windows x86_64 wheel | Archive size | Entries | SDK contents |
| --- | ---: | ---: | --- |
| `cp311` lean (`SLIMCV_INSTALL_SDK=OFF`) | 5,603,576 B (5.34 MiB) | 231 | 0 SDK libraries, 0 headers |
| `cp313` lean (`SLIMCV_INSTALL_SDK=OFF`) | 5,614,667 B (5.35 MiB) | 231 | 0 SDK libraries, 0 headers |
| `cp313` SDK (`SLIMCV_INSTALL_SDK=ON`) | 12,595,779 B (12.01 MiB) | 408 | `slimcv.lib`, 172 headers, `slimcvConfig.cmake` |

- Standalone Python 3.13 passed 3/3 tests in each mode with neither scikit-image nor SciPy installed.
- Python 3.11 (`numpy==2.4.6`) and Python 3.13 (`numpy==2.5.4`) each passed 7,139/7,139 tests in `test_api.py` and `test_slimcv_packaging.py` in each mode.
- The full curated Python 3.13 suite (154 test files) recorded 98,991 passes, 89 skips, 0 failures, and 0 errors in each mode. Normal dispatch took 375.88 s and forced scalar took 403.11 s.

Receipt `build/verify-receipts/t7-python-parity.json`.

## Wave 17 benchmark

The isolated Wave 17 run timed warmed, allocation-inclusive Python calls with one SlimCV worker on a Windows 11 x86_64 Intel64 host with 20 logical CPUs and AVX2 enabled. The reference was `scikit-image==0.26.0` with BLAS and OpenMP limited to one thread. Speedup is reference time divided by SlimCV time.

The run selected 411 native APIs and measured 396. It recorded 378 at or above 1.0x, 18 below 1.0x, 0 fallback calls, and 15 errors. The median was **3.783x**, the geometric mean **4.518x**, and the range **0.533x–792.885x**.

Receipt `build/verify-receipts/t8-benchmark-v010.json`.

The run used the source at `483bf4d` and the [benchmark runner](../benchmarks/run_slimcv_bench.py) added in `c8d40ac`.

## Verification scope and known limitations

Verification used one Windows x86_64 host and its WSL Ubuntu 24.04 environment. Some entry points retain NumPy or SciPy providers, and `fully_native` varies by entry point. The `.whl` and `.tgz` transport archives were discarded after verification (`archive_retained: false`).

### All 18 cases below 1.0x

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

### All 15 benchmark errors

| Benchmark error | APIs |
| --- | --- |
| Missing `matplotlib` | `draw.polygon_perimeter`, `draw.rectangle_perimeter`, `future.manual_lasso_segmentation`, `future.manual_polygon_segmentation`, `graph.show_rag`, `feature.plot_matched_features`, `filters.try_all_threshold` |
| Missing `PyWavelets` | `restoration.denoise_wavelet`, `restoration.estimate_sigma` |
| Missing `scikit-learn` | `feature.fisher_vector`, `feature.learn_gmm` |
| Missing `dask` | `util.apply_parallel` |
| Empty image stack | `io.pop` |
| Missing `_unused.key` fixture | `io.load_sift`, `io.load_surf` |

## Roadmap

The [OPENCV_MATLAB_CANDIDATES.md](OPENCV_MATLAB_CANDIDATES.md) catalog describes 25 potential native operators. The [spec/api.json](../spec/api.json) inventory tracks the current public API surface.
