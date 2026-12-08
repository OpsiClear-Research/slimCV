# SlimCV

**SlimCV** is a C++20 image processing library with AVX2, OpenMP, and WebAssembly SIMD128/pthreads support. It provides **434** `scikit-image 0.26.0`-compatible image-processing APIs across **17 modules** from a single shared native core — shipped as a lean NumPy-only Python wheel (`~6.0 MiB`), a native CMake SDK (`slimcv::slimcv`), and `@slimcv/wasm` (`1.9 MB`).

## Why SlimCV?

- **Pure image-processing surface:** Covers all `434` image-processing functions and classes without bundling sample datasets, Matplotlib plotting helpers, SciPy, or Dask.
- **Lean runtime dependencies:** Python requires only `numpy>=1.24` via a thin `nanobind` extension (`python/slimcv/__init__.py` + generated `.pyi` stubs); C++ has no external runtime dependencies beyond the standard library and optional OpenMP.
- **Deterministic execution & IEEE-754 discipline:** Built with `-ffp-contract=off -fno-fast-math`. Defaults to `1` thread; opt into multi-threading via `set_num_threads(n)`.
- **Four-layer verification:** Checked with Lean 4 proofs + canonical-LF source pins, LLVM-IR/Z3 SMT checks, ASan/UBSan + parity suites, and AVX2 Roofline/MCA benchmarks (`kernelverify run`).

## Quick Start

### Python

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
| `graph` | 14 | `route_through_array`, `shortest_path`, `MCP*`, `RAG`, `rag_mean_color`, `cut_normalized` |
| `io` | 11 | Netpbm (`PGM`/`PPM`) & uncompressed `BMP` `imread`/`imsave`, `ImageCollection` |
| `exposure` | 10 | `equalize_hist`, `equalize_adapthist`, `match_histograms`, `adjust_gamma` |
| `metrics` | 10 | `structural_similarity`, `peak_signal_noise_ratio`, `hausdorff_distance`, `adapted_rand_error` |
| `future` | 5 | `TrainableSegmenter`, `fit_segmenter`, `predict_segmenter`, `manual_*_segmentation` |
| `data` | 4 | `checkerboard`, `shepp_logan_phantom`, `binary_blobs`, `file_hash` |
| `registration` | 3 | `phase_cross_correlation`, `optical_flow_ilk`, `optical_flow_tvl1` |

See [spec/api.json](spec/api.json) for exact signatures and test mappings.

## Function & Class Graph

### Module Pipeline & Example Functions

```mermaid
flowchart TB
    subgraph Intake["Input, Synthetic Data & Utilities"]
        IO["io (11)\nimread, imsave, ImageCollection"]
        DATA["data (4)\ncheckerboard, binary_blobs, shepp_logan_phantom"]
        UTIL["util (22)\ncrop, montage, view_as_windows, img_as_float64"]
    end

    subgraph Preprocess["Color, Exposure & Geometry"]
        COLOR["color (41)\nrgb2gray, rgb2lab, rgb2hsv, label2rgb"]
        EXPOSURE["exposure (10)\nequalize_hist, equalize_adapthist, adjust_gamma"]
        TRANSFORM["transform (38)\nresize, warp, radon, hough_line, AffineTransform"]
    end

    subgraph Signal["Filtering, Restoration & Morphology"]
        FILTERS["filters (99)\ngaussian, sobel, median, frangi, threshold_otsu"]
        RESTORATION["restoration (17)\ndenoise_tv_chambolle, denoise_bilateral, richardson_lucy"]
        MORPH["morphology (47)\nbinary_erosion, skeletonize, reconstruction, disk"]
    end

    subgraph Vision["Features, Registration & Segmentation"]
        FEATURE["feature (40)\ncanny, corner_harris, ORB, SIFT, hog, peak_local_max"]
        REG["registration (3)\nphase_cross_correlation, optical_flow_ilk, optical_flow_tvl1"]
        SEG["segmentation (20) & future (5)\nslic, watershed, felzenszwalb, TrainableSegmenter"]
    end

    subgraph GraphMeasure["Graph, Measurement, Metrics & Drawing"]
        GRAPH["graph (14)\nMCP, RAG, rag_mean_color, cut_normalized, pixel_graph"]
        MEASURE["measure (35)\nlabel, regionprops, find_contours, marching_cubes, ransac"]
        METRICS["metrics (10)\nstructural_similarity, hausdorff_distance, adapted_rand_error"]
        DRAW["draw (18)\nline, polygon, disk, bezier_curve"]
    end

    IO --> COLOR
    DATA --> COLOR
    UTIL --> COLOR
    COLOR --> EXPOSURE
    COLOR --> FILTERS
    COLOR --> RESTORATION
    EXPOSURE --> FILTERS
    TRANSFORM --> FILTERS
    TRANSFORM --> REG
    RESTORATION --> FILTERS
    FILTERS --> MORPH
    FILTERS --> FEATURE
    FILTERS --> SEG
    MORPH --> SEG
    MORPH --> MEASURE
    FEATURE --> REG
    FEATURE --> TRANSFORM
    FEATURE --> MEASURE
    SEG --> GRAPH
    SEG --> MEASURE
    SEG --> COLOR
    GRAPH --> SEG
    GRAPH --> MEASURE
    MEASURE --> METRICS
    MEASURE --> DRAW
    DRAW --> IO
```

### `slimcv.graph` Classes & Connected Functions

All `slimcv.graph` classes and algorithms run natively in C++20 without `networkx` or `scipy.sparse`:

```mermaid
flowchart LR
    subgraph MCPFamily["Minimum-Cost Path (C++ GraphPathsGrid)"]
        GRID["GraphPathsGrid\nshape, strides, offsets, move_mask"]
        MCP["MCP\nfind_costs, traceback, goal_reached"]
        MCPG["MCP_Geometric\nEuclidean offset weighting"]
        MCPC["MCP_Connect\ncreate_connection"]
        MCPF["MCP_Flexible\ntravel_cost, examine_neighbor, update_node"]
        RTA["route_through_array()"]
        SP["shortest_path()"]

        MCP -->|"lattice backend"| GRID
        MCPG -->|"inherits"| MCP
        MCPC -->|"inherits"| MCP
        MCPF -->|"inherits"| MCP
        RTA -->|"uses"| MCPG
        RTA -->|"uses"| MCP
        SP -->|"uses"| GRID
    end

    subgraph RAGFamily["Region Adjacency Graph (NetworkX-compatible)"]
        RMC["rag_mean_color()"]
        RB["rag_boundary()"]
        RAG["RAG\nnodes, edges, degree, adj, merge_nodes, copy"]
        VIEWS["NodeView / EdgeView / DegreeView"]
        CT["cut_threshold()"]
        CN["cut_normalized()"]
        MH["merge_hierarchical()"]

        RMC -->|"builds"| RAG
        RB -->|"builds"| RAG
        RAG -->|"exposes"| VIEWS
        RAG -->|"partition"| CT
        RAG -->|"spectral cut"| CN
        RAG -->|"merge"| MH
    end

    subgraph SparseFamily["Sparse Pixel Graph (SciPy CSR-compatible)"]
        PG["pixel_graph()"]
        CSRA["csr_array\ndata, indptr, indices, shape, toarray"]
        CSRM["csr_matrix"]
        CP["central_pixel()"]

        CSRM -->|"inherits"| CSRA
        PG -->|"builds"| CSRM
        PG -->|"builds"| CSRA
        CSRA -->|"queried by"| CP
    end
```

## Speed Comparison vs. scikit-image

Measured single-threaded (`1` thread on both sides, `OPENBLAS/MKL/OMP/BLIS_NUM_THREADS=1`), allocation-inclusive warmed Python calls on `256x256` inputs (`repeat=5`, Windows 11 x86-64 Intel AVX2, Python 3.13, NumPy 2.5.4, SciPy 1.18.1, `scikit-image 0.26.0`, pre-Wave-4 `v0.1.0` benchmark baseline). Across `395` measured functions from the current `434`-API surface: **`381` faster (`>= 1.0x`), `14` slower (`< 1.0x`), median `3.70x`, geometric mean `4.46x`** (`0.62x`–`706.93x`).

| API (`256x256`, 1 thread) | Dtype | `scikit-image` 0.26.0 | SlimCV | Speedup |
| --- | --- | ---: | ---: | ---: |
| `graph.rag_mean_color` | `float64` | 129.80 ms | 0.18 ms | **706.9x** |
| `morphology.thin` | `uint8` | 136.85 ms | 1.33 ms | **103.3x** |
| `restoration.unwrap_phase` | `float64` | 13.80 ms | 0.18 ms | **76.2x** |
| `transform.hough_circle_peaks` | `float64` | 490.97 ms | 6.49 ms | **75.6x** |
| `exposure.equalize_hist` | `uint8` | 2.41 ms | 0.035 ms | **68.5x** |
| `graph.pixel_graph` | `float64` | 19.72 ms | 0.31 ms | **62.9x** |
| `graph.route_through_array` | `float64` | 11.34 ms | 0.58 ms | **19.6x** |
| `filters.median` | `float64` | 7.21 ms | 0.40 ms | **18.0x** |
| `metrics.hausdorff_distance` | `uint8` | 0.109 ms | 0.006 ms | **17.5x** |
| `feature.hog` | `float64` | 31.67 ms | 2.52 ms | **12.6x** |
| `morphology.reconstruction` | `float64` | 6.71 ms | 0.54 ms | **12.4x** |
| `filters.sobel` | `float64` | 0.685 ms | 0.075 ms | **9.1x** |
| `filters.gaussian` | `float64` | 0.592 ms | 0.080 ms | **7.4x** |
| `registration.phase_cross_correlation` | `float64` | 1.68 ms | 0.32 ms | **5.3x** |
| `transform.resize` | `float64` | 1.16 ms | 0.23 ms | **5.1x** |
| `metrics.structural_similarity` | `float64` | 3.52 ms | 0.94 ms | **3.8x** |
| `segmentation.watershed` | `float64` | 7.12 ms | 2.41 ms | **3.0x** |
| `feature.canny` | `float64` | 8.23 ms | 3.46 ms | **2.4x** |
| `color.rgb2lab` | `float64` | 9.82 ms | 4.68 ms | **2.1x** |
| `segmentation.slic` | `float64` | 13.18 ms | 9.24 ms | **1.4x** |
| `draw.polygon` *(micro-call)* | `float64` | 0.014 ms | 0.021 ms | 0.68x |
| `util.slice_along_axes` *(micro-call)* | `float64` | 0.001 ms | 0.002 ms | 0.62x |

> **Notes:** Results depend on CPU, image size, dtype, and thread count (`slimcv.set_num_threads`). Thin microsecond-scale helpers (`14 / 395` functions `< 1.0x`, such as `util.slice_along_axes` and `draw.polygon`) can be slower than pure-Python/NumPy calls due to binding dispatch overhead. Reproduce locally with `python benchmarks/run_slimcv_bench.py`.

## Verification & Testing

```bash
# Python parity against scikit-image 0.26.0 (normal + scalar dispatch)
pip install ".[test]"
pytest -q tests/
SLIMCV_DISABLE_SIMD=1 pytest -q tests/

# Native C++ CTests + Scalar fallback
SLIMCV_DISABLE_SIMD=1 ctest --test-dir build/native --output-on-failure

# 4-Layer Formal, SMT, Sanitizer & Performance Verification
kernelverify run
```

## Repository Layout & License

- `include/slimcv/image.hpp` & `src/bindings.cpp` — Public C++20 SDK headers and shared C++20/AVX2 core + `nanobind` bindings
- `python/slimcv/__init__.py` — Minimal Python wrapper exposing compiled submodules
- `wasm/scripts/build.sh` — Emscripten C++20/SIMD128/pthreads build & TypeScript wrapper
- `formal/run_formal.py` & [kernelverify.toml](kernelverify.toml) — Lean 4 proofs, Z3 LLVM-IR checks, and performance gates
- **License & Attribution:** SlimCV is licensed under **Apache-2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). Upstream API interfaces (`scikit-image 0.26.0`), vendored `pocketfft`, and reference notices retain their original BSD/MIT licenses under [third_party/README.md](third_party/README.md).
