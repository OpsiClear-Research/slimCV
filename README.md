# SlimCV

[![CI](https://github.com/OpsiClear-Research/slimCV/actions/workflows/ci.yml/badge.svg)](https://github.com/OpsiClear-Research/slimCV/actions/workflows/ci.yml)
[![Formal Verification](https://github.com/OpsiClear-Research/slimCV/actions/workflows/formal.yml/badge.svg)](https://github.com/OpsiClear-Research/slimCV/actions/workflows/formal.yml)
[![WebAssembly](https://github.com/OpsiClear-Research/slimCV/actions/workflows/wasm.yml/badge.svg)](https://github.com/OpsiClear-Research/slimCV/actions/workflows/wasm.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/OpsiClear-Research/slimCV?include_prereleases)](https://github.com/OpsiClear-Research/slimCV/releases)

**SlimCV** is a C++20 image processing and computer vision library. Use it from Python with NumPy, from the native CMake SDK (`slimcv::slimcv`), or from JavaScript/TypeScript with `@slimcv/wasm`. The native SDK also exposes a [C ABI](#c-abi) for selected operations.

**Current source (0.1.0, beta).** The [API catalogs](#api-coverage) declare **735** functions and classes: **434** targeting scikit-image 0.26.0 and **301** SlimCV extensions. WebAssembly targets **734** of these entries. These counts describe the interfaces, not full parity for every dtype, option or backend. Check the assets for your tag on [GitHub Releases](https://github.com/OpsiClear-Research/slimCV/releases); build from source for the APIs described here.

## Why SlimCV?

- **Lean Python runtime:** Python ≥ 3.10 and NumPy ≥ 1.24. The `nanobind` extension does not require SciPy or scikit-image at runtime.
- **CPU first:** Use eager calls or compile reusable pipelines. The default worker limit is one; raise it with `set_num_threads(n)`. Native builds support runtime SIMD dispatch and optional OpenMP. Selected operations can use CUDA, Vulkan or WebGPU.
- **[Verification](#verification--testing):** Reference comparisons, native and WebAssembly tests, and targeted Lean and Z3 checks have distinct scopes. Device execution requires separate evidence.

## Quick Start

### Python

Release wheels target CPython 3.11–3.13 on Linux and Windows x86-64. The Linux wheels and C++ SDK are built and tested on Ubuntu 24.04 (glibc 2.39). The wheels use the `linux_x86_64` tag, not a `manylinux` tag.

For Python 3.10 or 3.14, or Linux systems with older runtime libraries, build from the repository root with a C++20 compiler, CMake and OpenMP. The isolated build uses NumPy 2 headers; the installed extension supports NumPy 1.24 or later where available for your Python version.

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

**Rank filters.** All 31 `slimcv.filters.rank` operations, including percentile, bilateral and histogram filters, accept 1D–4D `uint8` and `uint16` arrays. Use a footprint with as many axes as the input. For example, `slimcv.filters.rank.median(volume, np.ones((3, 3, 3), dtype=bool))` includes neighboring slices of a 3D volume. `windowed_histogram` appends a bin axis to the input shape.

**PNG.** `slimcv.io.imread` and `slimcv.io.imsave` support static grayscale, grayscale + alpha, RGB and RGBA images, including Adam7 interlacing. They use Python’s standard-library `zlib`, not Pillow. The limit is 512 MiB of expanded pixels. Animation, metadata round-tripping and color-profile or gamma correction are not supported.

- Reads preserve 8- and 16-bit samples as `uint8` and `uint16`. Grayscale is `(H, W)`; other images have a trailing channel axis. Reads expand 1/2/4-bit grayscale to `uint8` over `[0, 255]`, indexed color to RGB(A), and `tRNS` transparency to alpha. `as_gray=True` composites alpha over white and leaves plain grayscale unchanged.
- Save to a `.png` path or pass `format="png"`. Writes preserve `uint16` and otherwise default to 8 bits. Options include `compress_level` (`-1` to `9`), `interlace=True`, `bits=1`, `2` or `4` for grayscale or indexed data, and `palette` (an `N × 3` or `N × 4` `uint8` array) for single-channel indices.

### C++20 CMake SDK

The Windows x86-64 SDK and wheels are built with Visual Studio 2022 (MSVC v143). Use the latest [Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) for the wheels. To link the static SDK, use up-to-date Visual Studio 2022 17.14 build tools or newer.

Use the `slimcv-sdk-<platform>.tar.gz` release archive or build, test and install the static SDK from source (CMake ≥ 3.20, C and C++ compilers):

```bash
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DSLIMCV_INSTALL_SDK=ON
cmake --build build/native --config Release --parallel 8
ctest --test-dir build/native -C Release --output-on-failure
cmake --install build/native --config Release --prefix build/sdk-install
```

Native pipeline builds enable `SLIMCV_AVX512` and `SLIMCV_NEON` by default on supported targets. Pointwise kernels check CPU and OS support at runtime: AVX2 and AVX-512 F/BW/DQ/VL with ZMM state enabled (also CD and FMA on MSVC), or ARM64 NEON with floating-point support. Otherwise they use the portable path.

OpenMP is on by default; configure with `-DSLIMCV_OPENMP=OFF` to omit it. Native builds enable the dynamic Vulkan loader by default, not CUDA. For a CPU-only build set `-DSLIMCV_VULKAN=OFF -DSLIMCV_CUDA=OFF`. See [device builds and verification](#device-builds-and-verification) for prerequisites and commands.

In your downstream `CMakeLists.txt`:

```cmake
find_package(slimcv CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE slimcv::slimcv)
```

```cpp
#include <slimcv/image.hpp>
#include <cstdint>
#include <vector>

void detect_edges(const std::uint8_t* rgb, std::size_t depth, std::size_t h, std::size_t w,
                  std::vector<double>& edges) {
    slimcv::set_num_threads(4);
    const std::size_t shape[]{depth, h, w};  // input: [depth, h, w, 3]
    auto gray = slimcv::rgb2gray(rgb, shape);
    edges.resize(gray.size());
    slimcv::sobel_into(gray.data(), edges.data(), shape);
}
```

The `image.hpp` shape overloads take a `std::span<const std::size_t>` of 1–4 positive spatial extents in place of `height, width`. Use contiguous row-major buffers and omit the trailing RGB channel count from the shape. The `height, width` form remains available for 2D images.

### C ABI

Include [`<slimcv/slimcv_c.h>`](include/slimcv/slimcv_c.h) and link the same `slimcv::slimcv` target. Enable C and C++ in your CMake project; the implementation needs a C++ linker. ABI v1 covers selected 2D filters, resize/remap, distance transform, stereo SGM and pose estimation, plus opaque handles for image pipelines, TSDF volumes and multi-object tracking. It is not a C binding for the whole catalog or a separate shared library.

Supply contiguous buffers in the declared types and sizes. Check for `SLIMCV_OK` (non-null for handle creation), read `slimcv_last_error()` on failure and destroy each handle with its matching `*_destroy` function. See the [C examples](tests/test_c_abi_native.c).

### WebAssembly (`@slimcv/wasm`)

Install the `.tgz` release package or build with Node.js 24, Ninja and the [pinned Emscripten SDK](wasm/emsdk-version.txt) activated:

```bash
cd wasm
npm ci
npm run build
node scripts/verify_api_completeness.mjs
npm run test:unit
npm test
npm pack --dry-run
```

The earlier **1.9 MB** figure is historical. Use `npm pack --dry-run` for the current compressed package and unpacked sizes; the size of `dist/slimcv.wasm` alone is different.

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

> **Browser requirement:** This SIMD128/pthreads build needs `SharedArrayBuffer` and cross-origin isolation even with one worker. Serve with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.

## API Coverage

### Compatibility catalog (434 APIs)

[spec/api.json](spec/api.json) lists 406 functions and 28 classes in 17 modules, with signatures, implementation status and test mappings. The table and architecture diagram below cover this catalog only.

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
| `io` | 11 | `imread`/`imsave` for PNG, Netpbm (`PGM`/`PPM`), uncompressed BMP and NPY, `ImageCollection` |
| `exposure` | 10 | `equalize_hist`, `equalize_adapthist`, `match_histograms`, `adjust_gamma` |
| `metrics` | 10 | `structural_similarity`, `peak_signal_noise_ratio`, `hausdorff_distance`, `adapted_rand_error` |
| `future` | 5 | `TrainableSegmenter`, `fit_segmenter`, `predict_segmenter`, `manual_*_segmentation` |
| `data` | 4 | `checkerboard`, `shepp_logan_phantom`, `binary_blobs`, `file_hash` |
| `registration` | 3 | `phase_cross_correlation`, `optical_flow_ilk`, `optical_flow_tvl1` |

**Spatial rank.** The following support scalar fields with 1–4 spatial axes. For multichannel inputs, a designated channel axis does not count toward spatial rank.

- `measure.label` (connected components) and generic measurements in `measure.regionprops` and `measure.regionprops_table`. Planar measurements remain 2D.
- `morphology.isotropic_*`, the `morphology.max_tree` family and `morphology.remove_objects_by_distance`.
- `segmentation.expand_labels`, `segmentation.random_walker`, `segmentation.slic`, `feature.match_template` and `metrics.structural_similarity` (windowed SSIM).

### SlimCV extensions (301 APIs)

[spec/extensions.json](spec/extensions.json) lists signatures, C++ headers, tests and WebAssembly support. Seven additional modules bring the Python total to 24:

| Module | APIs | Examples |
| --- | ---: | --- |
| `calib3d` | 41 | Camera calibration, pose estimation, stereo matching and structure from motion |
| `fft` | 14 | Real and complex FFTs, cosine/sine transforms and wavelets |
| `linalg` | 24 | Matrix factorizations, sparse solvers and rotations |
| `optimize` | 5 | Least squares, L-BFGS and bundle adjustment |
| `spatial` | 16 | Nearest neighbors, assignment, triangulation and polygon operations |
| `tracking` | 16 | Kalman filters, multi-object tracking and video stabilization |
| `vision3d` | 30 | Point cloud registration, `TSDFVolume`, `patchmatch_mvs` and mesh processing |

The other 155 entries extend 13 original modules, including image codecs, computational photography, segmentation and optical flow. The WebAssembly manifest includes **300 of 301** extensions; `feature.match_template_metric` is the exception. The original `feature.match_template` is separate.

**Stereo disparity.** Pass the integer minimum from `calib3d.stereo_bm` or `stereo_sgm` to both `filter_disparity_wls` and `reproject_image_to_3d` as the trailing `min_disparity=0` argument. Use pixels (divide native Q4 values by 16). Nonfinite or below-minimum values are missing; negative disparities can be valid. WLS returns `min_disparity - 1` for unfilled holes. Reprojection with `handle_missing_values=True` maps holes to `(0, 0, 10000)`.

## Function & Class Graph

### Module Pipeline & Example Functions

Representative functions from the original 17 modules:

![SlimCV functional architecture across 17 modules and 434 APIs](docs/assets/slimcv-architecture.svg)

### `slimcv.graph` Classes & Connected Functions

All `slimcv.graph` classes and algorithms run natively in C++20 without `networkx` or `scipy.sparse`:

![SlimCV graph module classes and connected functions](docs/assets/slimcv-graph-classes.svg)

### Opt-in execution pipelines

`slimcv.graph` operates on **data graphs** such as neighboring regions. A pipeline builds an **execution graph** of calls and dependencies. Ordinary calls stay eager: explicitly capture SlimCV functions, class constructors or custom callbacks, then compile once and reuse the plan.

**Python** (using `rgb` from Quick Start):

```python
p = slimcv.Pipeline()
x = p.input()
gray = p.rgb2gray(x)
edges = p.sobel(p.gaussian(gray, sigma=1.2, mode="reflect"))
mask = p.greater(edges, 0.1)
labels = p.call(slimcv.measure.label, mask, connectivity=2)
count = p.pure(np.count_nonzero, mask)
plan = p.compile(labels, count)
regions, pixels = plan.run(rgb)
print(plan.explain())
```

Pass inputs in `p.input()` order. Python and JavaScript return one result directly or multiple results in compile order (tuple or array). For a method on a computed object, pass the object as a dependency: `p.call(lambda model, data: model.predict(data), model_node, data_node)`.

**C++20** (`Pipeline<V>` accepts application values; `Pipeline<Image>` supports image transforms directly):

```cpp
#include <slimcv/pipeline.hpp>

using namespace slimcv::pipeline;

auto make_edge_plan() {
    Pipeline<Image> p;
    auto x = p.input();
    auto gray = p.transform(x, {Op::rgb2gray});
    auto edges = p.transform(gray, {Op::sobel});
    return p.compile({edges});
}
```

Call `plan.run(inputs)` with a `std::span<const Image>` to get a vector of outputs. For the RGB volume above, use `auto view = View::from_shape(rgb, shape, DType::u8, 3);` (omit `3` for grayscale). `Image(view)` copies the pixels. To borrow them, use `Image::borrow(view, owner)` with a `std::shared_ptr<void>` that keeps the buffer alive and stable. Generic nodes take a name, dependencies and a callback, e.g. `p.pure("square", {x}, [](auto args) { return *args[0] * *args[0]; })` on a `Pipeline<double>`.

**WebAssembly** (inside the Quick Start `try` block):

```js
const p = sdk.pipeline();
const x = p.input();
const gray = p.call(sdk.color.rgb2gray, x);
const plan = p.compile(p.call(sdk.filters.sobel, gray));
try {
  console.log(plan.run(rgb).shape, plan.explain());
} finally {
  plan.dispose();
  p.dispose();
}
```

Both `dispose()` methods are idempotent. `sdk.destroy()` also cleans up outstanding builders and plans.

**What the optimizer may change**

- `p.call(fn, ...args)` preserves capture order and runs even if its result is unused. Tuning never replays it. Use it for I/O, mutation, randomness, or an eager wrapper whose exact behavior matters. Python also accepts keyword arguments.
- Pass a SlimCV function directly, not a wrapper, for automatic dispatch. The planner checks identity, arguments, dtype, shape and layout before tuning the worker budget. Unsupported signatures and stateful operations keep the original call. Eligible `resize` and `butterworth` calls can reuse coordinate tables and frequency gains in a bounded per-plan cache, never image contents or arbitrary callback results.
- `p.pure(fn, ...args)` permits pruning and reordering. Results must depend only on inputs, without mutation, side effects or reliance on object identity. `p.variants([fn1, fn2], ...args)` additionally promises equivalent results; only one implementation runs per invocation.
- `p.constant(value)` declares an immutable value (primitives only in Python and JavaScript). C++ may **execute `pure` at compile time** for arithmetic, enum or string values when all dependencies are explicit constants and no tuning signature is supplied. Python and JavaScript callbacks run only at execution time on the calling thread.
- Native C++ plans can run independent image branches concurrently. Only opt in to C++ `parallel_pure` for thread-safe callbacks.
- For explicit image transforms, the planner can share repeated expressions, remove redundant casts and clamps, simplify comparisons and double inversions of Boolean masks, and reuse buffers after their last use. Ordered calls block fusion. Separately requested transforms retain distinct outputs even when they compute the same values. `plan.explain()` reports `clamps_removed`, `predicates_removed`, `inversions_removed`, and `owning_copies`.

**Image transforms.** Explicit transforms use C++ SDK semantics, not necessarily bit-for-bit Python wrapper behavior. They accept 1–4 nonempty spatial axes (`uint8`, `float32`, `float64`). Only `rgb2gray` expects an **extra** trailing axis of length 3 and removes it: `(D, H, W, 3)` becomes `(D, H, W)`. Other transforms treat every axis as spatial, even one of length 1 or 3. Calls through `p.call` retain each function's dimensional limits; planar geometry such as `transform.rotate` remains 2D.

- `rgb2gray`, `gaussian`, `sobel`, `prewitt` and `scharr` normalize `uint8` to `[0, 1]` in double precision. Gaussian smooths along every spatial axis and defaults to `sigma=1`, `truncate=4` and `mode="nearest"`; `"reflect"` is also supported.
- `p.gaussian(x, precision="precise")` is the default. For a **2D `float32`** input, `p.gaussian(x, precision="fast")` uses `float32` weights and accumulation instead of double precision. This can change rounding, threshold masks and results near the limits of `float32`. Other ranks and dtypes are rejected in fast mode. This option is for explicit transforms; `slimcv.filters.gaussian` is unchanged.
- Sobel, Prewitt and Scharr return a signed derivative in 1D and the root mean square of the directional derivatives in 2D–4D. A leading axis is not a batch of independent images.
- `float32` and `float64` cast **without** normalization. On floating-point arrays, `scale(x, factor)` and `add(x, offset)` use scalar literals and round to the array dtype after each operation. `clamp(x)` clips to `[0, 1]`.
- `greater(x, threshold)` compares directly to a double threshold and returns a Boolean mask. The native image engine accepts Boolean input for `invert`, `greater`, `integral` and `remap`.
- Python also exposes `box_filter`, `iir_gaussian`, `parabolic_envelope`, `integral`, `binary_pointwise` and 2D `remap` as pipeline steps. JavaScript uses camelCase, e.g. `p.boxFilter(x, 2, 'reflect')`.

**Reusing output storage.** For a single input and a single chain of explicit transforms, supply a writable output of the exact result shape and dtype:

```python
p = slimcv.Pipeline()
gray = p.float32(p.rgb2gray(p.input()))
plan = p.compile(p.clamp(p.add(p.scale(gray, 1.2), -0.1)))
out = np.empty(rgb.shape[:-1], dtype=np.float32)
plan.run_into(out, rgb)  # returns out itself

# Reuse one filter plan for a signal, a volume and a 4D array.
p = slimcv.Pipeline()
edges = p.compile(p.sobel(p.gaussian(p.input(), sigma=1.2)))
for shape in [(128,), (8, 32, 32), (5, 8, 32, 32)]:
    data = np.zeros(shape, dtype=np.float32)
    data[tuple(n // 2 for n in shape)] = 1
    result = np.empty_like(data)
    edges.run_into(result, data)
```

Python `run_into` avoids input and output conversion copies and requires aligned, native-endian, C-contiguous NumPy arrays. Use `run` for strided inputs. Web `plan.runInto(out, image)` returns a live `HeapNDArray` supplied by the same SDK, e.g. `out = sdk.allocHeapArray([depth, h, w], 'float32')` for a volume. Use a same-SDK heap input to avoid an upload and call `out.dispose()` when done. Partial overlap is invalid; exact aliasing is allowed only for safe pointwise chains preserving shape and dtype. Scratch space and GPU transfers may still be needed.

**Choosing a native backend.** Set `SLIMCV_PIPELINE_BACKEND` before running a plan:

| Value | Behavior |
| --- | --- |
| `auto` (default) | Explicit image chains start on CPU and may switch to CUDA on repeated calls based on timing and transfer costs. They do not automatically select Vulkan. Separately, some eager kernels such as remap and stereo SGM use work-size thresholds and prefer CUDA, then Vulkan, then CPU. |
| `cpu` | Use CPU for host calls. Also set `SLIMCV_DISABLE_SIMD=1` to request scalar execution. |
| `cuda` | Request the first visible CUDA device. Eligible host branches can share uploads and common prefixes; results return to the host. |
| `vulkan` | Request Vulkan compute. Image chains support selected 1D/2D operations, not `float64` input or precise Gaussian. Gaussian requires 2D `float32` and `precision="fast"`. Some stages, including `integral`, require device FP64 support. |

Both GPU preferences **allow CPU fallback** for host `run` and `run_into`, including unsupported layouts, in-place execution, unsupported operations or device failures. For example, GPU pipeline remap accepts interpolation orders 0 and 1, not cubic. Inspect `plan.explain()` after execution for `backend=cpu`, `backend=cuda` or `backend=vulkan`. `slimcv.gpu_available()` probes Vulkan only when `vulkan` is requested and CUDA otherwise. Availability does not establish which backend ran.

**WebGPU.** JavaScript `plan.run()` and `runInto()` use WebAssembly. `await plan.runAsync(image, { backend: 'auto' })` tries WebGPU for eligible single-input chains of explicit 1D/2D transforms and falls back to WebAssembly if unsupported. Use `'cpu'` to skip WebGPU or `'webgpu'` to reject unsupported cases instead of falling back. WebGPU uses `float32` arithmetic; `allowFloat64Downcast: true` permits precision loss for `float64` inputs or stages and precise Gaussian.

**Keeping images on CUDA.** `DeviceImage` and `run_device` are CUDA-only, independent of the host backend preference. Start Python with `SLIMCV_PIPELINE_BACKEND=cuda` for the availability check below. To avoid transferring pixels between calls, upload once and pass each `DeviceImage` to the next plan. Using `rgb` from Quick Start:

```python
if slimcv.gpu_available():
    p = slimcv.Pipeline()
    gray_plan = p.compile(p.rgb2gray(p.input()))
    p = slimcv.Pipeline()
    blur_plan = p.compile(p.gaussian(p.input(), sigma=1.2))

    image = slimcv.DeviceImage.upload(rgb, rgb=True)
    image = gray_plan.run_device(image)
    for _ in range(3):
        image = blur_plan.run_device(image)
    smoothed = image.download()
```

- `upload` takes an aligned, C-contiguous NumPy array with a native `uint8`, `float32`, `float64` or `bool` dtype without metadata. Use 1–4 nonempty spatial axes (at most `INT_MAX / 3` pixels). Only pass `rgb=True` for an extra trailing axis of length 3 feeding `rgb2gray`.
- `image.orient(orientation)` applies an EXIF orientation (1–8). `image.crop(top, left, height, width, orientation=1)` crops first, then applies the orientation without downloading pixels. For example, `image.crop(0, 0, 128, 256, orientation=6)` rotates the top-left rectangle 90° clockwise, producing 256 rows and 128 columns. The rectangle must be nonempty and inside the image. Both operations act on the last two spatial axes of a 2D–4D device image, preserving leading axes, RGB channels and pixel bits.
- `run_device` accepts one input and one or more outputs made from supported explicit image transforms. Start with `rgb2gray` for RGB input. Use host plans for callbacks and extended steps such as `remap` and `box_filter`. One output returns a `DeviceImage`; multiple outputs return a tuple in compile order. Shared prefixes stay on the GPU. For example, with an uploaded 2D `float32` image:

  ```python
  p = slimcv.Pipeline()
  blur = p.gaussian(p.input(), precision="fast")
  edges = p.compile(p.sobel(blur), p.scharr(blur))
  sobel, scharr = edges.run_device(image)
  ```

- Upload makes an immutable snapshot. `run_device` leaves its input unchanged; `download()` returns an independent NumPy copy. Calls are synchronous. You can reuse an image across plans. Dropping the last reference releases its storage for reuse in a bounded cache.
- This path ignores the backend preference and **never falls back to CPU**. CUDA unavailability or failure, active stream capture, incompatible floating-point modes and NaNs in floating-point transform results raise `RuntimeError`. Use `run` on host arrays if you need automatic fallback.

In C++, include `<slimcv/pipeline_gpu.hpp>` and use `slimcv::pipeline::DeviceImage::upload(view)`, `image.run(ops)` with a span of `Transform`, and `image.download()` to get an owning `Image`. Use `image.orient(op)` or `image.crop(top, left, height, width, op)` with a `slimcv::DihedralOp`. Copies of a `DeviceImage` share its device storage.

**CPU image chains.** `plan.explain()` reports `rgb=streamed` for a `uint8` RGB → grayscale → Gaussian → gradient mask chain that runs in strips. `gaussian=streamed` means gradient masks consume a floating-point Gaussian result a few rows at a time. For multiple masks, `prefix=streamed` marks the shared blur and `shared-derivatives` marks the shared neighborhood calculation. Each mask retains its own threshold and output buffer. Requesting the blurred image as an additional output keeps the full image.

**Tuning and persistence.** Set `slimcv.set_num_threads(n)` (default `1`) and reuse plans with representative inputs. The planner starts with lightweight estimates for concurrency, cache sizes, bandwidth, compute throughput and worker startup cost. It compares tile sizes and worker counts across real runs without running calibration benchmarks on the first call. C++ `pure` accepts an optional tuning signature.

To calibrate on your machine, call `slimcv.hardware_report()` after setting the worker limit and before running your plans. It returns JSON; check the `*_measured` flags to see which probes succeeded. Inspect `plan.explain()` for dispatch, resource reuse and timings, and `slimcv.tuning_report()` for tuning state.

The thread setting is a cap. An image plan can choose one worker even at a higher cap. When comparing schedules, the plan reports each schedule’s first timing but starts its moving average (`mean_us`) with the second measurement, so worker startup does not dominate the comparison. `samples` includes the first measurement.

For whole-image and volume CPU stencils without a saved choice, the planner compares teams using three warm timings per team. It smooths their rolling median to limit the effect of isolated delays. `mean_us` still reports the moving average, not the selection score.

For compute-intensive catalog calls such as large Gaussian volumes, `plan.explain()` shows `warm_median_ns` once a worker budget has three warm timings. The planner excludes the first call after switching budgets from this median, but includes it in `samples` and `mean_ns`. It periodically revisits other budgets using normal calls; it never reruns an input just to time it.

For repeated tiny, single-transform NumPy calls with one CPU execution choice, the plan times the first four runs, then every 32nd repeat and each change of layout, transform or execution settings. `samples` counts measured runs only.

For 3D and 4D `float32` Sobel and Scharr chains, the CPU checks the values entering the derivative on each run, including the first. `gradient=factored` means the calculation could be separated without changing rounding. `gradient=ordered` keeps the original accumulation order, and `gradient=mixed` means tiles used different paths. A preceding Gaussian does not need to run again when the check fails.

- Native choices stay in memory unless you set `SLIMCV_TUNING_PATH` before first use or call `slimcv.set_tuning_path(path)`. Use a trusted private file and allow a sibling `.lock` file. Switching paths and normal shutdown flush automatically; call `slimcv.flush_tuning()` for durability and error reporting. `slimcv.set_tuning_path("")` resets to fresh memory-only storage.
- `slimcv.export_tuning()` returns a portable snapshot string. `slimcv.import_tuning(snapshot)` validates it before merging, rejecting corruption and hardware or build mismatches. Web uses `sdk.hardwareReport()`, `sdk.tuningReport()`, `sdk.exportTuning()` and `sdk.importTuning(snapshot)`; store the string yourself.

## Speed Comparison vs. scikit-image (historical Windows results)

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

These figures describe that receipt only. For a current comparison, use Python 3.11 or later (required by scikit-image 0.26.0), install the benchmark dependencies and run the **406 functions in the original catalog** from the repository root. This excludes classes and extensions. The report under `build/benchmarks/` lists timings, errors and fallbacks separately.

```bash
python -m pip install ".[benchmark]"
python benchmarks/run_slimcv_bench.py --size 256 --workers 1 --repeats 5 --target-ms 4
```

## Optimization gaps (historical measurements)

<details>
<summary>CPU and CUDA pipelines, Python catalog results, and native versus WebAssembly timings</summary>

These measurements describe earlier builds, not the current checkout. Receipt names refer to local files under `build/verify-receipts/`, not packaged evidence. Paired time changes compare the candidate with the previous release: negative means faster. Library ratios divide reference time by SlimCV time: above 1 favors SlimCV. Worker caps are limits, not observed team sizes.

### CPU pipelines

On an i7-12700K under WSL2 (AVX2), `--strict-stability` rejected the host before workloads ran: one-worker copy bandwidth was 0.405× and then 0.656× the frozen baseline (`phases-cpu-gaps-final-preflight.json`). In the full run, one-worker bandwidth was 0.236× baseline and `stability.valid` was `false` (`phases-cpu-gaps-final.json`).

Of 15 workloads, only `sobel_mask_4k` at cap 4 exceeded its limit. Its five-pair median was 3.385 ms versus 2.431 ms in the unchanged `pipeline-cpu-release-frozen.json`: **1.39× against a 1.25× limit**. Neither a stable regression nor a pass is established. Repeat on an idle host with matched affinity and comparable copy bandwidth before accepting a baseline change.

#### First calls and warm calls

Eight fresh-process old/new pairs (`phases-cold-gaps-final.json`) gave median paired time changes of −2.0% for the 4K Sobel mask, −26.7% for the 8K inverted mask, +13.7% for the 8M-voxel Gaussian and +2.4% for 1080p RGB edges. This comparison uses the previous release, not the frozen gate reference.

Warm, allocation-inclusive changes over 12 alternating pairs (`phases-matched-gaps-measured.json`):

| Workload | Cap 1 | Cap 4 |
| --- | ---: | ---: |
| Strided contrast | +3.4% | +3.1% |
| Signed 1D Sobel | −1.8% | −15.3% |
| Sobel mask, 640×1296 | −5.3% | −5.4% |
| Gaussian | +4.2% | +19.5% |

#### Standalone Gaussian and accuracy

The three-way comparison used 24 balanced rounds of warm, allocation-inclusive calls on `float32` input, sigma 1, radius 4, nearest borders (`gaussian-precision-release1.json`). These are median times in µs. The fast mode's maximum absolute difference from precise was 2.39 × 10⁻⁷ or less on these inputs; masks close to a threshold can change.

| Image | Worker cap | Precise (default) | Fast | OpenCV 5.1 |
| --- | ---: | ---: | ---: | ---: |
| 256² | 1 | 49.59 | 26.58 | 38.89 |
| 256² | 4 | 49.80 | 26.34 | 39.60 |
| 1024² | 1 | 935.47 | 548.94 | 843.27 |
| 1024² | 4 | 310.54 | 237.07 | 223.18 |

Against the preceding release, paired precise times at 1024² and cap 4 fell 21.8%, 28.8% and 5.7% for 5, 9 and 17 taps. At 256² and cap 4 the 9- and 17-tap cases instead rose 5.1% and 3.0% (`pipeline-solo-gaussian-common-release1.json`). These comparisons do not replace the CPU gate.

The frozen CPU pipeline reference is **not** a standalone Gaussian baseline. The CPU and CUDA Gaussian performance checks ran without a baseline (`gaussian-perf-cpu.json`, `gaussian-perf-cuda.json`). The separate attempt to freeze one failed because the fast 5-tap timings at cap 1 were unstable (`gaussian-freeze-baseline.json`).

All 68 small and 24 larger mixed-library cases passed numerical checks with no mask disagreements (`phases-compare-gaps-final.json`, `compare-solo-gaps-final-{1,4}.json`). The 31² cases cover `float32`, `float64` and `uint8`, contiguous, transposed, stepped and reversed inputs; contrast is float-only. They do not measure large strided-image throughput.

### CUDA: residency versus host calls

With three resident outputs (Sobel, Scharr and a Prewitt mask), sharing a single Gaussian instead of running three separate plans gave a median paired speedup of 1.25× in precise mode and 1.03× in fast mode. The 24 paired rounds used 640×1296 `float32` input and excluded upload and download (`gaussian-device-release1.json`).

All nine workloads on one RTX 4090 matched forced CPU output shape, dtype and byte digest (`phases-cuda-gaps-final.json`). The repeated chains ran three Gaussian plans, then Gaussian with Sobel and an optional threshold. Host CUDA returned pixels after each plan; resident CUDA uploaded once and downloaded once.

| 640×1296, median of 21 warm samples | CPU, cap 1 | Host CUDA | Resident CUDA |
| --- | ---: | ---: | ---: |
| Float32 edges | 5.24 ms | 11.15 ms | 2.69 ms |
| Boolean mask | 6.16 ms | 8.76 ms | 1.35 ms |

Residency helped both chains. An isolated host `float32` Gaussian still took 1.30 ms on CUDA versus 0.91 ms on one CPU worker.

In 24 alternating forced-CUDA pairs, warm call time changed by −6.8% for RGB edges, −7.9% for `float32` Gaussian, +2.2% for a Sobel mask and +6.4% for an inverted byte mask. Three concurrent RGB jobs took +1.3% and won only 11/24 pairs: **no demonstrated concurrency gain**. Each round used 13 allocation-inclusive samples at 640×1296 except the 1024×2048 byte mask (`pipeline-solo-gpu-gaps-measured.json`).

Requiring two devices correctly rejected this host (`phases-cuda-gaps-final-require-two.json`). Multi-GPU throughput and overlap still need a manual CI run on suitable hardware.

### Python catalog

**The runner now requires output verification before timing every API.** All 406 fixtures passed with no fallbacks, errors or partial checks. Two verification runs covered the 273 newly checked fixtures (`gaps-verify-families.json`) and the previous 133 (`gaps-verify-previous.json`). Together they matched the five-repeat run exactly by API, effective size, dtype and worker count. These runs used one repeat and a 0.01 ms target for output checks only. They establish agreement on these fixtures, not general equivalence.

The timing results come from the earlier WSL2 run (size 256, one worker, five repeats, 4 ms batches; `phases-catalog-gaps-final.json`). It measured all 406 APIs without errors or fallbacks, checking 133 outputs in-run and timing the other 273 without checks. Against scikit-image 0.26.0, 402 rows reached parity or better, up from 400. The geometric mean ratio was 7.404×; 159 rows were noisy and six were within 5% of parity.

Four rows fell below parity. A focused run with 15 repeats and 5 ms batches flagged no noisy rows (`phases-catalog-gaps-review.json`):

| API | Full run | Focused |
| --- | ---: | ---: |
| `future.predict_segmenter` | 0.967× | 0.994× |
| `io.concatenate_images` | 0.975× | 1.113× |
| `measure.moments_central` | 0.786× (noisy) | 1.406× |
| `util.label_points` | 0.657× (noisy) | 1.263× |

A separate balanced comparison covered the six previously below-parity rows in 18 paired rounds (`gaps-catalog-paired-measured.json`):

| API | Full run | Paired | Fixture |
| --- | ---: | ---: | --- |
| `io.push` | 1.521× | 1.545× | Sub-microsecond stack operation |
| `io.pop` | 1.236× | 1.248× | Pre-seeded stack |
| `io.imread_collection_wrapper` | 1.463× | 1.396× | Construction only, not decoding |
| `measure.blur_effect` | 7.104× (noisy) | 6.274× | Blur score |
| `morphology.mirror_footprint` | 6.791× | 6.107× | Footprint reversal |
| `future.predict_segmenter` | 0.967× | 1.008× | Custom callback: effectively tied, not native forest inference |

Empty lasso and polygon masks now match exactly, including the default integer dtype, under headless `Agg`. This does not test interactive selection. Image round trips use BMP, not PNG; SIFT and SURF use distinct descriptor files. `graph.cut_normalized` and `measure.ransac` use per-library graphs and line models with matched data and seeds. `restoration.cycle_spin` and `restoration.denoise_invariant` use the same SlimCV TV denoiser on both sides, so they do not compare denoisers.

To repeat the full catalog, use the benchmark command immediately above this report.

### Native and WebAssembly coverage

Preallocated 512² pipelines, one worker, 101 warm samples. WebAssembly cells show the range of run medians in µs before → after, in old/new/new/old order. Native cells show candidate medians. Chromium ran headless on Windows, not under Node. The Gaussian probe used the default `precise` mode. The SIMD labels describe the reported dispatch, not evidence of native SIMD execution for `fast` Gaussian in WebAssembly.

| Runtime | Contrast mask (µs) | Gaussian, sigma 1 nearest (µs) |
| --- | ---: | ---: |
| Node.js WebAssembly SIMD128 | 2,007–2,053 → 95–103 | 2,737–2,800 → 624–648 |
| Chromium 158 WebAssembly SIMD128 | 2,335–2,440 → 80 | 2,665–2,865 → 695 |
| Windows C++ AVX2 | 102.6 | 220.2 |
| WSL2 Linux C++ AVX2 | 73.2 | 282.8 |

Checksums agreed across runtimes at 256² and 512². Masks matched exactly and maximum absolute Gaussian error was below 6×10⁻⁸. These single-host results do not isolate OS, compiler or runtime effects; they are not an OS ranking (`gaps-browser-first.json`, `gaps-node-release.json`, `gaps-native.json`).

QEMU NEON and Bochs AVX-512 each reproduced the exact 256² contrast mask (checksum 24,786). This establishes correctness for that mask only. Native ARM and AVX-512 timings still require manual CI runs on matching hardware.

</details>

## Verification & Testing

For a release dry run, dispatch [Release packages](.github/workflows/release.yml) on `main`, **not a tag**. It checks the six Python wheels, two native SDK archives and one WebAssembly npm package without publishing. A `v` tag must match the package version and still point to the verified commit to publish.

Tagged publication depends on native, Python, WebAssembly (including a packed-package smoke test) and formal checks for the tagged source. It does **not** certify GPU execution, every CPU instruction set, or performance. Rebuild and rerun on the target hardware; retain receipts with the corresponding revision and build settings. A skipped test, a matching result after CPU fallback or an old local log is not device evidence.

| Evidence | Scope |
| --- | --- |
| API and runtime tests | [Python exports](tests/test_extensions_api.py) and [WebAssembly completeness](wasm/scripts/verify_api_completeness.mjs) check names and kinds. Use the tests linked in each manifest for behavior. Node WebGPU tests use a simulated device, not a browser GPU. |
| [Lean 4](formal/lean/SlimCVProofs) | Structural models including worker partitions, buffer indexing, stereo paths and TSDF indices. Source pins detect changes to selected code regions; they do not prove that code implements the models. |
| [Z3](formal/smt) | Selected LLVM IR computations and mathematical models with negative controls. A real-arithmetic identity does not prove floating-point equivalence. |
| Runtime checks | CPU boundary tests, normal and forced-scalar Gaussian cases, and ASan/UBSan. The separate CUDA run checks actual device dispatch, resident outputs and memory access with Compute Sanitizer. These are sampled checks, not proofs for all inputs. |
| Measurements | Gaussian throughput and worker scaling on CPU; resident versus transfer-inclusive timings and shared versus independent branches on CUDA. Results apply to the measured workloads and hardware. |

### Formal checks and CPU receipts

Run from the repository root with `python` on `PATH`. For the formal suite install `z3-solver`, `clang++` and the [repository Lean toolchain](formal/lean/lean-toolchain) including Lake. Require the tools and validate the newly generated receipt:

```bash
python -m pip install z3-solver
python formal/run_formal.py --all --require-tools --receipt build/verify-receipts/formal-verify.json
python tools/verify_release_receipts.py --formal-receipt build/verify-receipts/formal-verify.json
```

For native receipts install KernelVerify C++ v0.3 built with `-DKV_ENABLE_LLVM=ON`, with `kv_slim_resize`, `kv_slim_fft` and `kv_slim_simd` beside `kernelverify`. The full CPU registry requires Linux x86-64 with AVX2, GCC, OpenMP, CMake, Ninja, ASan/UBSan, `clang++`, `llvm-mca` and Z3.

```bash
python -m pip install -Ccmake.define.SLIMCV_VULKAN=OFF -Ccmake.define.SLIMCV_CUDA=OFF ".[test]" z3-solver
mkdir -p build/verify-receipts
kernelverify contract --registry kernelverify.json
kernelverify receipt --registry kernelverify.json --out build/verify-receipts/kv-cpu.json
python tools/verify_release_receipts.py --kernelverify-receipt build/verify-receipts/kv-cpu.json
```

The CPU registry includes calibrated native kernel A/B timings and instruction throughput analysis. To run just that check:

```bash
kernelverify verify --registry kernelverify.json -v avx2-kernels-perf
```

### Extension performance receipts

On an idle host with the reference version of SlimCV installed, freeze a new baseline. Keep this file for the comparison; do not overwrite it with candidate measurements.

```bash
python formal/verify_extensions_perf.py --freeze-baseline build/verify-receipts/extensions-baseline.json
```

Install the candidate on the same host with the same CPU affinity, then run:

```bash
kernelverify contract --registry kernelverify-extensions.json
kernelverify receipt --registry kernelverify-extensions.json --out build/verify-receipts/kv-extensions.json
python tools/verify_release_receipts.py --kernelverify-receipt build/verify-receipts/kv-extensions.json
```

The check validates outputs and compares warm, single-worker CPU medians for **11 cases** across the seven additional modules. The original seven cases are joined by a prime-size inverse real FFT (8 × 61 × 67) and convex hulls with all 128, 1,024 or 4,096 points on the boundary. **Freeze a fresh baseline with the reference version installed**; seven-case baselines and receipts no longer qualify. Each candidate median must be at most **1.25×** its own reference time. These workloads do not cover every extension API or establish GPU performance.

### Device builds and verification

Build the native test and Python extension with matching flags. These Bash examples use Ninja and separate build trees. Use a fresh Python environment for each backend. The `--vulkan-only` and `--cuda-only` tests require the requested device; ordinary CPU tests do not. For KernelVerify, keep the matching `test_gpu_backends_native` executable on `PATH` (the configuration subdirectory for multi-config builds).

**Vulkan** requires a Vulkan 1.1 loader and compute-capable driver at runtime, not a Vulkan SDK at build time. Check the reported device: a software Vulkan implementation is not evidence of hardware acceleration.

```bash
cmake -S . -B build/vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DSLIMCV_VULKAN=ON -DSLIMCV_CUDA=OFF
cmake --build build/vulkan --target test_gpu_backends_native
python -m pip install -Ccmake.define.SLIMCV_VULKAN=ON -Ccmake.define.SLIMCV_CUDA=OFF ".[test]"
export PATH="$PWD/build/vulkan:$PATH"
SLIMCV_PIPELINE_BACKEND=vulkan test_gpu_backends_native --vulkan-only
python -m pytest -q -rs tests/test_gpu_dispatch.py -k vulkan
mkdir -p build/verify-receipts
kernelverify contract --registry kernelverify-vulkan.json
kernelverify receipt --registry kernelverify-vulkan.json --out build/verify-receipts/kv-vulkan.json
python tools/verify_release_receipts.py --kernelverify-receipt build/verify-receipts/kv-vulkan.json
```

**CUDA** requires CUDA Toolkit 11.2+ (Driver API and NVRTC), a compatible NVIDIA driver and a visible GPU. On Windows set `CUDA_PATH` to the toolkit root. First use can include runtime compilation; native builds can embed one architecture with e.g. `-DSLIMCV_CUDA_ARCH=89`. The CUDA registry also needs `clang++`, Z3 and `compute-sanitizer` on `PATH` for mask and memory checks.

```bash
cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DSLIMCV_CUDA=ON -DSLIMCV_VULKAN=OFF
cmake --build build/cuda --target test_gpu_backends_native
python -m pip install -Ccmake.define.SLIMCV_CUDA=ON -Ccmake.define.SLIMCV_VULKAN=OFF ".[test]" z3-solver
export PATH="$PWD/build/cuda:$PATH"
SLIMCV_PIPELINE_BACKEND=cuda test_gpu_backends_native --cuda-only
SLIMCV_PIPELINE_BACKEND=cuda python -m pytest -q tests/test_pipeline_gpu.py
mkdir -p build/verify-receipts
kernelverify contract --registry kernelverify-cuda.json
kernelverify receipt --registry kernelverify-cuda.json --out build/verify-receipts/kv-cuda.json
python tools/verify_release_receipts.py --kernelverify-receipt build/verify-receipts/kv-cuda.json
```

### Bounded schedule comparison

```bash
python formal/verify_schedule.py --out build/verify-receipts/schedule --kernelverify /path/to/kernelverify
```

This example compares ways to compute a precise 9-tap Gaussian followed by Sobel and Scharr masks. It checks both outputs against unfused operations and records the executed schedule. The optional KernelVerify `optimality` command checks the selected cost against the complete **declared** schedule space. The objective counts logical arithmetic, not machine instructions or latency. The graph and cost assumptions are available in `model.json` alongside `claim.json` and the execution evidence.

Use `--backend cuda` for the forced-device case or `--pairs 10` for separate warm timings against independent plans. Omit `--kernelverify` to export the inputs without claiming a checked optimum.

### Standalone threshold-mask checks

Run `python formal/smt/verify_mask_equiv.py --json` for the bounded source checks. To test the installed extension, run `python formal/verify_masks.py --backend cpu --receipt masks.json`, then `python tools/verify_release_receipts.py --mask-receipt masks.json --check-fingerprint`. For device evidence, use `--backend cuda` and add `--require-cuda` to the validation command.

### Standalone Gaussian checks

For explicit pipeline transforms, the default `precise` path is compared bitwise with the unfused SDK. Opt-in `fast` is limited to 2D `float32`: the checks compare it with independently rounded `float32` arithmetic and bound the sampled error against a double-precision reference. It need not match `precise` bitwise or produce identical threshold masks.

```bash
backend=cpu  # or cuda
out=build/verify-receipts
python formal/verify_gaussian.py --backend "$backend" --receipt "$out/gaussian-$backend.json"
python formal/verify_gaussian_perf.py --backend "$backend" --quick --receipt "$out/gaussian-perf-$backend.json"
python tools/verify_release_receipts.py --gaussian-receipt "$out/gaussian-$backend.json"
python tools/verify_release_receipts.py --gaussian-receipt "$out/gaussian-perf-$backend.json"
```

Add `--require-cuda` to either Gaussian validation command to reject CPU evidence. Receipt validation checks the recorded evidence, not its authorship.

Keep the machine idle. The performance check rejects unstable calibration before or after the workload. CPU worker counts of 1 and 4 are **caps**, not guaranteed team sizes. Timings alone do not establish a speedup over an earlier build. To check for regressions, add `--freeze-baseline FILE` to the performance command to save a new reference, then `--baseline FILE` on a later run with the same hardware, affinity, backend and `--quick` setting. Use a separate file for `--receipt`.

### Broader parity tests

The `.[test]` extra installs the scikit-image 0.26.0 reference on Python 3.11 and later. On Python 3.10 it omits that reference; run `python -m pytest -q tests/test_slimcv_packaging.py tests/test_threshold_mean.py` for standalone coverage. Release CI checks source builds on 3.10 and 3.14 separately from the published wheels, including the NumPy 1.24.0 minimum on 3.10 and 3.11.

For full parity, use Python 3.11–3.13 with `.[test]` installed and the native SDK built as above. Run from the repository root. The WebAssembly Quick Start lists the separate Node checks.

```bash
python -m pytest -q tests/
SLIMCV_PIPELINE_BACKEND=cpu SLIMCV_DISABLE_SIMD=1 python -m pytest -q tests/
SLIMCV_PIPELINE_BACKEND=cpu SLIMCV_DISABLE_SIMD=1 ctest --test-dir build/native -C Release --output-on-failure
```

### Pipeline benchmarks

The separate `python formal/verify_perf.py` checks selected AVX2 kernels and requires `clang++` and `llvm-mca`. Treat host calibration and modeled instruction throughput as workload-specific evidence, not a measure of whole-library hardware utilization.

**CPU calibration.** Keep the machine idle and use the same CPU affinity and worker caps for both runs. In the JSON receipt, `stability.stable` describes conditions during the run; `stability.valid` also checks comparability with the baseline. Inspect `stability.warnings` for noisy or drifting calibration, including memory bandwidth, and possible contention. `--strict-stability` makes these warnings fail verification. Use `--preflight` to require two consistent opening calibrations before running workloads; it also enables strict stability. `isolated_cost` separates first-use costs from warm timings and estimates how many calls repay plan setup.

```bash
# Freeze a passing CPU reference in a new file. Warm workloads pool five
# fresh processes (35 pairs with --quick); large workloads use the median
# of five independent cold plan/eager pairs. Keep the same CPU affinity.
python formal/verify_pipeline_perf.py --quick --workers 4 \
    --freeze-baseline build/verify-receipts/pipeline-cpu-frozen.json

# Run a later build on the same host with matching worker caps.
python formal/verify_pipeline_perf.py --quick --workers 4 \
    --baseline build/verify-receipts/pipeline-cpu-frozen.json \
    --receipt build/verify-receipts/pipeline-cpu-comparison.json
```

**CPU library comparison.** Install `.[benchmark]` as above. The default is contiguous `float32`. Use `--dtype` and `--layout` to compare the same pixels across layouts (noncontiguous layouts require size ≥ 2). Timings include packing and normalization. `uint8` filters use `[0, 1]` normalization and `float64` scores. Contrast requires floating-point input: it is omitted for `uint8` unless explicitly requested, in which case the command rejects the combination. Inspect numerical errors and mask disagreements alongside timings.

```bash
python benchmarks/compare_pipeline.py --size 256 1024 --workers 4 --repeat 7 \
    --output build/benchmarks/comparison.json
python benchmarks/compare_pipeline.py --quick --workers 1 \
    --dtype float32 float64 uint8 --layout contiguous transposed stepped reversed
```

**CUDA.** With a CUDA-enabled Python build, run the following command from the repository root. It tests every device visible through `CUDA_VISIBLE_DEVICES` in a separate process, checks CUDA dispatch and exact CPU agreement, and reports isolated and resident timings as JSON. With two or more distinct GPUs it also measures concurrent execution. The default minimum is one device; add `--min-devices 2` to require two. Missing required devices, CPU fallback or a mismatch cause a nonzero exit.

```bash
python benchmarks/verify_pipeline_cuda.py --shape 640 1296 --repeat 21
```

**C++ and Node.js.** After the Release SDK and WebAssembly builds above, run these from the repository root (single-config example). Both probes use one CPU worker and preallocated outputs for the same 256² and 512² contrast masks and Gaussian blurs. Each JSON line reports median and p95 latency, a checksum and maximum error against an independent reference.

```bash
cmake --build build/native --config Release --target benchmark_pipeline_portable
SLIMCV_PIPELINE_BACKEND=cpu ./build/native/benchmark_pipeline_portable
node wasm/scripts/portable.mjs
```

**Browser.** Serve `wasm/` with the cross-origin isolation headers required by the SDK. In the console of a page at the server root, run `await import('/scripts/portable.mjs')`. This runs the same workloads and validation as Node.js. Reload the page for a fresh run.

**Hardware CI.** In the manual CI workflow, select `pipeline_neon` (hosted ARM64) or `pipeline_avx512` to compare native and scalar timings. By default, `pipeline_avx512_runner` uses a self-hosted Linux x64 runner labelled `avx512`. Select `ubuntu-latest` to use a GitHub-hosted runner instead. Hosted CPUs are not guaranteed to support AVX-512, and the job fails if the CPU lacks support. The contrast probe rejects a different SIMD backend. For a CUDA runner, select `pipeline_cuda` and set `pipeline_cuda_min_devices` to the number of visible devices required. Download the job artifacts for per-device or per-ISA results.

For Visual Studio, build the same CMake target and run `build\native\Release\benchmark_pipeline_portable.exe`.

## Repository Layout & License

- `include/slimcv/image.hpp` & `src/bindings.cpp` — Public C++20 SDK headers and shared C++20/AVX2 core + `nanobind` bindings
- `python/slimcv/__init__.py` — Minimal Python wrapper exposing compiled submodules
- `wasm/scripts/build.sh` — Emscripten C++20/SIMD128/pthreads build & TypeScript wrapper
- KernelVerify registries: [CPU](kernelverify.json), [extension performance](kernelverify-extensions.json), [CUDA](kernelverify-cuda.json) and [Vulkan](kernelverify-vulkan.json). [kernelverify.toml](kernelverify.toml) is only for the legacy Python 0.1 runner.
- `build/` and `scratch/` — Local outputs and experiments. Keep binaries and temporary probes out of source control and use fresh builds, not scratch executables, for verification.
- **License & Attribution:** SlimCV is licensed under **Apache-2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). Upstream API interfaces (`scikit-image 0.26.0`), vendored `pocketfft`, and reference notices retain their original BSD/MIT licenses under [third_party/README.md](third_party/README.md).
