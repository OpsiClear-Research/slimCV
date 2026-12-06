# SlimCV

SlimCV is a C++20 image processing library with runtime-dispatched AVX2 SIMD on x86 and OpenMP parallelism. It provides lean nanobind bindings (`import slimcv`), a CMake C++ SDK (`slimcv::slimcv`), and a WebAssembly SDK (`@slimcv/wasm`) with SIMD128 and pthreads.

## Quick Start

### Python

```sh
pip install .
```

The lean wheel defaults to `SLIMCV_INSTALL_SDK=OFF`. Use `pip install ".[compat]"` to install the optional `scikit-image==0.26.0` fallback. To disable scikit-image compatibility forwarding in your process:

```python
import slimcv

slimcv.set_fallback_enabled(False)
```

### C++20

Replace `<prefix>` with your SDK installation directory.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSLIMCV_INSTALL_SDK=ON && cmake --build build --config Release && cmake --install build --config Release --prefix <prefix>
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

The post-Astra-Max v0.1.0 source snapshot at commit `9c126b8` contains **1,540 tracked files**.

### Native C++20 and installed CMake SDK

The native verification includes 10 C++20 algebraic proof suites run by `graph_algebra_proof_native`. Both Release builds verified installed CMake SDK consumers with `-DSLIMCV_EXPECT_OPENMP=ON`.

| Release toolchain | Normal dispatch | Forced scalar (`SLIMCV_DISABLE_SIMD=1`) | Installed SDK consumers | Static library |
| --- | ---: | ---: | ---: | --- |
| Windows MSVC 19.44.35225.0 | 125/125 (10.19 s) | 125/125 (7.28 s) | 124/124 (7.55 s) | `slimcv.lib`, 34,098,340 B (32.52 MiB) |
| WSL Ubuntu 24.04 GCC 13.3.0 | 125/125 (7.16 s) | 125/125 (7.67 s) | 124/124 (2.01 s) | `libslimcv.a`, 18,685,888 B (17.82 MiB) |

The MSVC and GCC C++ core tests passed before the final `_core`-only optimization. Both the `cp313` and `cp311` wheels built cleanly with the final `/O2` compile-option change in `CMakeLists.txt` and binding optimization in `bind_draw_multiblock_lbp.cpp`.

### WebAssembly SDK

The `@slimcv/wasm@0.1.0` package verified 477/477 APIs (`missing=0`, `kind_mismatch=0`). All 33/33 SIMD128+pthreads runtime tests passed, with 3 workers and 4 dispatches recorded. The packed consumer smoke test passed. The `slimcv.wasm` binary was 5,843,155 B (5.57 MiB). The packed `.tgz` was 3,743,256 B (3.57 MiB) and was discarded after verification.

### Python wheels and parity

| Windows x86_64 wheel | Archive size | Entries | SDK contents |
| --- | ---: | ---: | --- |
| `cp313` lean (`SLIMCV_INSTALL_SDK=OFF`) | 5,629,287 B (5.37 MiB) | 231 | 0 SDK libraries, 0 headers |
| `cp311` lean (`SLIMCV_INSTALL_SDK=OFF`) | 5,614,596 B (5.35 MiB) | 231 | 0 SDK libraries, 0 headers |

- Standalone Python 3.13.14 (`numpy==2.5.4`) ran without `scikit-image` or `scipy`, including standalone `compare_images`. It passed **8/8** in normal dispatch (2.13 s) and **8/8** in forced scalar mode (1.71 s).
- The full curated 155-file suite on Python 3.13.14 (`numpy==2.5.4`) ran before the `_draw_multiblock_lbp` `/O2` patch. Each mode recorded 99,058 passed, 89 skipped, 0 failed, and 0 errors. Normal dispatch took 371.42 s and forced scalar took 382.98 s.

The final affected suite covered `test_slimcv_packaging.py`, `test_mark_lbp_enabled_public.py`, `test_audit_safety_regressions.py`, `test_api.py`, and `test_reconstruction_public_fastpaths.py`.

| Python | NumPy | Normal dispatch | Forced scalar (`SLIMCV_DISABLE_SIMD=1`) |
| --- | --- | ---: | ---: |
| 3.13.14 | `numpy==2.5.4` | **7,260/7,260** (115.11 s) | **7,260/7,260** (118.74 s) |
| 3.11.11 | `numpy==2.4.6` | **7,260/7,260** (130.86 s) | **7,260/7,260** (134.52 s) |

The native, SDK, WebAssembly, and Python verification results are recorded in `build/verify-receipts/t10-post-astra-verify.json`. All `.whl` and `.tgz` archives were discarded after verification (`archive_retained: false`).

### Isolated one-thread benchmark

Both runs timed warmed, allocation-inclusive Python calls with one SlimCV worker on a Windows 11 x86_64 Intel64 host with 20 logical CPUs and AVX2 enabled. They used Python 3.13.14 and `scikit-image==0.26.0`, with BLAS and OpenMP limited to one thread. Speedup is reference time divided by SlimCV time.

The post-Astra-Max run selected 411 native APIs and **measured 396**. Of those, **382 (96.5%) were at or above 1.0x** and **14 were below 1.0x**, down from 18 in the Wave 17 baseline. The run recorded 0 fallbacks and 15 errors. The median was **3.689x**, the geometric mean **4.452x**, and the range **0.618x–706.935x**. The Wave 17 median was 3.783x and the geometric mean was 4.518x.

The historical Wave 17 baseline used source commit `483bf4d` and is recorded in `build/verify-receipts/t8-benchmark-v010.json`. The post-Astra-Max results are recorded in `build/verify-receipts/t10-benchmark-post-astra.json`. Both runs used the [isolated benchmark runner](benchmarks/run_slimcv_bench.py).

#### Before and after on optimization targets

The `cpp_ms` columns report measured SlimCV milliseconds from each receipt. Each speedup uses the reference timing from its own run.

| API | T8 cpp_ms | T10 cpp_ms | T8 speedup | T10 speedup |
| --- | ---: | ---: | ---: | ---: |
| `morphology.reconstruction` | 10.194 | 0.5417263157894737 | 0.608x | 12.392x |
| `morphology.h_maxima` | 8.73205 | 0.9847666666666667 | 0.738x | 6.050x |
| `morphology.h_minima` | 6.9656 | 1.2095444444444445 | 0.815x | 5.909x |
| `feature.draw_multiblock_lbp` | 0.2299 | 0.09728035714285714 | 0.845x | 3.251x |
| `util.compare_images` | 0.06927627118644067 | 0.021586363636363636 | 0.686x | 2.307x |
| `draw.line` | 0.002779310344827586 | 0.0016988235294117646 | 0.717x | 2.170x |
| `util.map_array` | 0.09828648648648648 | 0.03864222222222222 | 0.741x | 1.966x |
| `util.crop` | 0.0021025641025641025 | 0.001142528735632184 | 0.661x | 1.233x |
| `measure.shannon_entropy` | 0.6147772727272727 | 0.97604 | 0.725x | 0.908x |
| `util.slice_along_axes` | 0.0023701863354037267 | 0.001930708661417323 | 0.533x | 0.618x |
| `measure.regionprops` | 0.021461842105263158 | 0.05209902912621359 | 0.812x | 0.988x |
| `draw.polygon` | 0.008238095238095239 | 0.020833333333333332 | 0.835x | 0.680x |

#### Top 10 post-Astra-Max speedups

| API | Size | Dtype | Speedup |
| --- | ---: | --- | ---: |
| `graph.rag_mean_color` | 256 | `float64` | 706.9349x |
| `data.checkerboard` | 256 | `float64` | 116.4641x |
| `morphology.thin` | 256 | `uint8` | 103.2996x |
| `feature.corner_orientations` | 256 | `uint8` | 82.3158x |
| `transform.hough_ellipse` | 64 | `uint8` | 79.5389x |
| `restoration.unwrap_phase` | 256 | `float64` | 76.1951x |
| `transform.hough_circle_peaks` | 256 | `float64` | 75.6301x |
| `exposure.equalize_hist` | 256 | `uint8` | 68.4879x |
| `filters.threshold_minimum` | 256 | `float64` | 68.2394x |
| `filters.rank.sum` | 256 | `float64` | 67.0661x |

#### All 14 cases below 1.0x

| API | Size | Dtype | Speedup |
| --- | ---: | --- | ---: |
| `util.slice_along_axes` | 256 | `float64` | 0.6177x |
| `draw.polygon` | 256 | `float64` | 0.6802x |
| `io.concatenate_images` | 256 | `float64` | 0.8128x |
| `transform.order_angles_golden_ratio` | 256 | `float64` | 0.8307x |
| `util.img_as_bool` | 256 | `float64` | 0.8435x |
| `data.file_hash` | 256 | `float64` | 0.8917x |
| `morphology.flood_fill` | 256 | `float64` | 0.9058x |
| `measure.shannon_entropy` | 256 | `float64` | 0.9083x |
| `restoration.cycle_spin` | 256 | `float64` | 0.9205x |
| `morphology.footprint_rectangle` | 256 | `float64` | 0.9293x |
| `feature.graycomatrix` | 256 | `uint8` | 0.9296x |
| `future.predict_segmenter` | 256 | `float64` | 0.9681x |
| `restoration.denoise_invariant` | 256 | `float64` | 0.9867x |
| `measure.regionprops` | 256 | `uint8` | 0.9885x |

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

Verification used one Windows x86_64 host and its WSL Ubuntu 24.04 environment. Some entry points retain NumPy or SciPy providers, and `fully_native` varies by entry point.

See the [v0.1.0 Release Notes](docs/RELEASE_NOTES_v0.1.0.md).
