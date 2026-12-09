# SlimCV

[![CI](https://github.com/OpsiClear-Research/slimCV/actions/workflows/ci.yml/badge.svg)](https://github.com/OpsiClear-Research/slimCV/actions/workflows/ci.yml)
[![Formal Verification](https://github.com/OpsiClear-Research/slimCV/actions/workflows/formal.yml/badge.svg)](https://github.com/OpsiClear-Research/slimCV/actions/workflows/formal.yml)
[![WebAssembly](https://github.com/OpsiClear-Research/slimCV/actions/workflows/wasm.yml/badge.svg)](https://github.com/OpsiClear-Research/slimCV/actions/workflows/wasm.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/OpsiClear-Research/slimCV?include_prereleases)](https://github.com/OpsiClear-Research/slimCV/releases)

**SlimCV** is a C++20 image processing library with AVX2, OpenMP, and WebAssembly SIMD128/pthreads support. It provides **434** `scikit-image 0.26.0`-compatible image-processing APIs across **17 modules** from a single shared native core — shipped as a lean NumPy-only Python wheel (`~6.0 MiB`), a native CMake SDK (`slimcv::slimcv`), and `@slimcv/wasm` (`1.9 MB`).

## Why SlimCV?

- **Pure image-processing surface:** Covers all `434` image-processing functions and classes without bundling sample datasets, Matplotlib plotting helpers, SciPy, or Dask.
- **Lean runtime dependencies:** Python requires only `numpy>=1.24` via a thin `nanobind` extension (`python/slimcv/__init__.py` + generated `.pyi` stubs); C++ has no external runtime dependencies beyond the standard library and optional OpenMP.
- **Deterministic execution & compatibility:** Built with `-ffp-contract=off -fno-fast-math` for IEEE-754 floating-point discipline across GCC 13–15, MSVC 2022, and Emscripten 7.0; supports Python `>= 3.10` and NumPy `>= 1.24` (including NumPy `2.5+`). Defaults to `1` thread; opt into multi-threading via `set_num_threads(n)`.
- **Four-layer verification:** Verified in CI across **10 Lean 4 proof modules** (`61` axiom-checked theorems across `9` SHA-256 C++ source pins), **LLVM-IR symbolic equivalence proofs** with Z3 (`38` proved properties + `3` caught mutation controls), **AddressSanitizer / UndefinedBehaviorSanitizer** plus dual-path (AVX2 and scalar) parity suites, and **AVX2 hardware throughput gates** (`kernelverify run`).

## Quick Start

### Python

Prebuilt Linux and Windows `x86_64` wheels (`Python 3.11–3.13`) are published on [GitHub Releases](https://github.com/OpsiClear-Research/slimCV/releases) (`pip install slimcv-*.whl`), or build from source (`Python >= 3.10`, C++20 compiler, and CMake):

```bash
pip install .
```

```python
import numpy as np
import slimcv

slimcv.set_num_threads(4)  # default is 1 (serial)

rgb = np.random.default_rng(0).integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
gray = slimcv.color.rgb2gray(rgb)
blurred = slimcv.filters.gaussian(gray, sigma=1.2, mode="reflect")
edges = slimcv.filters.sobel(blurred)
thresh = slimcv.filters.threshold_otsu(blurred)
mask = edges > thresh
```

### C++20 CMake SDK

Prebuilt `slimcv-sdk-linux-x86_64.tar.gz` and `slimcv-sdk-windows-x86_64.tar.gz` archives are available on [GitHub Releases](https://github.com/OpsiClear-Research/slimCV/releases), or build and install from source:

```bash
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DSLIMCV_INSTALL_SDK=ON
cmake --build build/native --parallel 8
ctest --test-dir build/native --output-on-failure
cmake --install build/native --prefix build/sdk-install
```

In your downstream `CMakeLists.txt`:

```cmake
find_package(slimcv CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE slimcv::slimcv)
```

```cpp
#include <slimcv/image.hpp>
#include <cstdint>
#include <vector>

void detect_edges(const std::uint8_t* rgb, std::size_t h, std::size_t w, std::vector<double>& edges) {
    slimcv::set_num_threads(4);
    std::vector<double> gray(h * w);
    edges.resize(h * w);
    slimcv::rgb2gray_into(rgb, gray.data(), h, w);
    slimcv::sobel_into(gray.data(), edges.data(), h, w);
}
```

### WebAssembly (`@slimcv/wasm`)

Prebuilt `@slimcv/wasm` `.tgz` packages are available on [GitHub Releases](https://github.com/OpsiClear-Research/slimCV/releases), or build and test from source:

```bash
cd wasm && npm ci && bash scripts/build.sh && npm test
```

```js
import { initSlimCV, NDArray } from '@slimcv/wasm';

const sdk = await initSlimCV({ numThreads: 4 });
try {
  const rgb = new NDArray(new Uint8Array(256 * 256 * 3), [256, 256, 3], 'uint8');
  const gray = sdk.color.rgb2gray(rgb);
  const edges = sdk.filters.sobel(gray);
  console.log(edges.shape, edges.dtype);
} finally {
  await sdk.destroy();
}
```

> **Note:** Multi-threaded pthreads in browsers require cross-origin isolation headers (`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`).

## API Coverage (434 APIs)

| Module | APIs | Highlights |
| --- | ---: | --- |
| `filters` | 99 | `gaussian`, `sobel`, `scharr`, `frangi`, `median`, `threshold_*`, `rank.*` |
| `morphology` | 47 | `binary_*`, `isotropic_*`, `disk`, `skeletonize`, `reconstruction`, `flood_fill` |
| `color` | 41 | `rgb2gray`, `rgb2lab`, `rgb2hsv`, `label2rgb`, `separate_stains`, `deltaE_*` |
| `feature` | 40 | `canny`, `corner_harris`, `ORB`, `SIFT`, `BRIEF`, `CENSURE`, `Cascade`, `hog` |
| `transform` | 38 | `resize`, `rescale`, `warp`, `rotate`, `radon`, `iradon`, `hough_*`, `*Transform` |
| `measure` | 35 | `label`, `regionprops`, `find_contours`, `marching_cubes`, `moments`, `ransac` |
| `util` | 22 | `crop`, `montage`, `view_as_windows`, `invert`, `random_noise`, `img_as_*` |
| `segmentation` | 20 | `slic`, `watershed`, `felzenszwalb`, `quickshift`, `random_walker`, `chan_vese` |
| `draw` | 18 | `line`, `circle_perimeter`, `ellipse`, `polygon`, `bezier_curve`, `ellipsoid` |
| `restoration` | 17 | `denoise_tv_chambolle`, `denoise_bilateral`, `denoise_nl_means`, `richardson_lucy` |
| `graph` | 14 | `route_through_array`, `shortest_path`, Minimum-Cost Path (`MCP*`), Region Adjacency Graph (`RAG`, `rag_mean_color`), `cut_normalized` |
| `io` | 11 | Netpbm (`PGM`/`PPM`) & uncompressed `BMP` `imread`/`imsave`, `ImageCollection` |
| `exposure` | 10 | `equalize_hist`, `equalize_adapthist`, `match_histograms`, `adjust_gamma` |
| `metrics` | 10 | `structural_similarity`, `peak_signal_noise_ratio`, `hausdorff_distance`, `adapted_rand_error` |
| `future` | 5 | `TrainableSegmenter`, `fit_segmenter`, `predict_segmenter`, `manual_*_segmentation` |
| `data` | 4 | `checkerboard`, `shepp_logan_phantom`, `binary_blobs`, `file_hash` |
| `registration` | 3 | `phase_cross_correlation`, `optical_flow_ilk`, `optical_flow_tvl1` |

See [spec/api.json](spec/api.json) for exact signatures and test mappings.

## Function & Class Graph

### Module Pipeline & Example Functions

End-to-end view of SlimCV's 17 domain modules (`434` public APIs) and representative functions across each stage:

![SlimCV functional architecture across 17 modules and 434 APIs](docs/assets/slimcv-architecture.svg)

### `slimcv.graph` Classes & Connected Functions

All `slimcv.graph` classes and algorithms run natively in C++20 without `networkx` or `scipy.sparse`:

![SlimCV graph module classes and connected functions](docs/assets/slimcv-graph-classes.svg)

## Speed Comparison vs. scikit-image

Measured single-threaded (`1` thread on both sides, `OPENBLAS/MKL/OMP/BLIS_NUM_THREADS=1`), allocation-inclusive warmed Python calls on `256x256` inputs (`repeat=5`, Windows 11 x86-64 Intel AVX2, Python 3.13.8, NumPy 2.5.5, SciPy 1.18.1, `scikit-image 0.26.0`, receipt `t11-benchmark-micro-opt.json`). Across `391` measured functions out of `406` native functions (`15` reference-optional/fixture errors, `0` fallbacks): **`382` at least as fast (`>= 1.0x`), `9` slower (`< 1.0x`), median `4.45x`, geometric mean `4.99x`** (`0.17x`–`920.31x`).

| API (`256x256`, 1 thread) | Dtype | `scikit-image` 0.26.0 | SlimCV | Speedup |
| --- | --- | ---: | ---: | ---: |
| `graph.rag_mean_color` | `float64` | 130.66 ms | 0.15 ms | **854.5x** |
| `morphology.thin` | `uint8` | 140.92 ms | 1.25 ms | **113.1x** |
| `restoration.unwrap_phase` | `float64` | 13.68 ms | 0.16 ms | **87.6x** |
| `exposure.equalize_hist` | `uint8` | 2.01 ms | 0.028 ms | **72.5x** |
| `transform.hough_circle_peaks` | `float64` | 518.20 ms | 10.23 ms | **50.7x** |
| `metrics.hausdorff_distance` | `uint8` | 0.043 ms | 0.0012 ms | **35.4x** |
| `graph.pixel_graph` | `float64` | 21.67 ms | 0.97 ms | **22.2x** |
| `graph.route_through_array` | `float64` | 10.27 ms | 0.53 ms | **19.4x** |
| `filters.median` | `float64` | 6.64 ms | 0.36 ms | **18.7x** |
| `registration.phase_cross_correlation` | `float64` | 3.65 ms | 0.26 ms | **14.2x** |
| `draw.polygon` | `float64` | 0.0071 ms | 0.0005 ms | **12.9x** |
| `morphology.reconstruction` | `float64` | 8.23 ms | 0.69 ms | **11.9x** |
| `feature.hog` | `float64` | 31.94 ms | 2.81 ms | **11.4x** |
| `filters.sobel` | `float64` | 0.662 ms | 0.078 ms | **8.5x** |
| `filters.gaussian` | `float64` | 0.522 ms | 0.068 ms | **7.6x** |
| `metrics.structural_similarity` | `float64` | 4.50 ms | 0.70 ms | **6.5x** |
| `transform.resize` | `float64` | 0.720 ms | 0.115 ms | **6.3x** |
| `util.slice_along_axes` | `float64` | 0.0012 ms | 0.0002 ms | **5.2x** |
| `segmentation.watershed` | `float64` | 6.92 ms | 2.11 ms | **3.3x** |
| `color.rgb2lab` | `float64` | 9.46 ms | 3.24 ms | **2.9x** |
| `feature.canny` | `float64` | 4.17 ms | 1.57 ms | **2.7x** |
| `segmentation.slic` | `float64` | 16.59 ms | 6.62 ms | **2.5x** |
| `util.img_as_bool` | `float64` | 0.0071 ms | 0.0055 ms | **1.3x** |
| `transform.order_angles_golden_ratio` | `float64` | 0.0045 ms | 0.0037 ms | **1.2x** |
| `color.xyz_tristimulus_values` *(micro-call)* | `float64` | 0.0006 ms | 0.0009 ms | 0.67x |
| `data.file_hash` *(SHA-256)* | `float64` | 0.326 ms | 1.897 ms | 0.17x |

> **Notes:** Results depend on CPU, image size, dtype, and thread count (`slimcv.set_num_threads`). Remaining slower cases (`9 / 391`, such as sub-microsecond dict lookups in `color.xyz_tristimulus_values` or file hashing in `data.file_hash`) reflect small binding/I/O overhead rather than array compute kernels. Reproduce locally with `python benchmarks/run_slimcv_bench.py`.

## Verification & Testing

| Layer | Scope & Properties Verified | Coverage |
| --- | --- | --- |
| **Structural Proofs (Lean 4)** | Memory bounds, OpenMP partition coverage, overlap checks, border indexing, array views, frontier trees, and graph boundary Compressed Sparse Row (CSR) layout | `10` Lean 4 modules (`formal/lean/SlimCVProofs`), `61` axiom-checked theorems (`0` custom axioms), `9` SHA-256 C++ source pins |
| **Bit-Exact Refinement (LLVM-IR + Z3)** | Floating-point truncation and casting, Fast Fourier Transform (FFT) angle rounding, and 256-bit AVX2 vs. scalar lane equivalence | `38` proved bit-level properties + `3` caught mutation controls (`formal/smt`) |
| **Memory Safety & Numerical Parity** | AddressSanitizer and UndefinedBehaviorSanitizer C++ tests plus full parity against `scikit-image 0.26.0` on both AVX2 and `SLIMCV_DISABLE_SIMD=1` scalar paths | `125` native C++ CTests + cross-platform Python parity matrix on Linux and Windows |
| **Hardware Throughput** | Measured AVX2 speedups vs. scalar and instruction-throughput bounds (LLVM Machine Code Analyzer + host memory roofline) | Automated pass/fail gates via `formal/verify_perf.py` and `kernelverify run` |

```bash
# Python parity against scikit-image 0.26.0 (normal + scalar dispatch)
pip install ".[test]"
pytest -q tests/
SLIMCV_DISABLE_SIMD=1 pytest -q tests/

# Native C++ CTests + Scalar fallback
SLIMCV_DISABLE_SIMD=1 ctest --test-dir build/native --output-on-failure

# Four-layer formal, symbolic, sanitizer, and throughput verification
kernelverify run
```

## Repository Layout & License

- `include/slimcv/image.hpp` & `src/bindings.cpp` — Public C++20 SDK headers and shared C++20/AVX2 core + `nanobind` bindings
- `python/slimcv/__init__.py` — Minimal Python wrapper exposing compiled submodules
- `wasm/scripts/build.sh` — Emscripten C++20/SIMD128/pthreads build & TypeScript wrapper
- `formal/run_formal.py` & [kernelverify.toml](kernelverify.toml) — Lean 4 proofs, Z3 LLVM-IR symbolic checks, and AVX2 hardware throughput gates
- **License & Attribution:** SlimCV is licensed under **Apache-2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). Upstream API interfaces (`scikit-image 0.26.0`), vendored `pocketfft`, and reference notices retain their original BSD/MIT licenses under [third_party/README.md](third_party/README.md).
