# OpenCV and MATLAB Candidate Additions for the Native Operator Framework

Surveyed against committed source at `723ce1dea94a` by an independent read-only GPT-6.2 Astra review (`max` reasoning effort), updated for current `main` (`181badb230e402f663dd22c087fb03af8e777a12`).

> [!NOTE]
> This is an **optional future candidate catalog**, not an active dispatch queue, coverage claim, or authorization to begin implementation without an explicit owner scope decision.

## Survey Scope, Cost Definitions, and Licensing Screen

- **Already implemented natively and excluded**: equivalents shipped under scikit-image names, including `gaussian` (`GaussianBlur`), `canny`, `SIFT`, `equalize_adapthist` (`CLAHE`), `watershed`, `reconstruction` (`imreconstruct`), `label` (`bwlabel`/`bwconncomp`), `regionprops`, `radon`/`iradon`, `chan_vese`/`active_contour`, `slic`, `denoise_bilateral`, `phase_cross_correlation`, `match_template`, `probabilistic_hough_line`/`hough_circle`, `find_contours`, `warp`/`warp_coords`, `morphology` open/close/tophat/blackhat/gradient, `threshold_otsu`/`threshold_local`, `median`, `integral_image`, `ORB`/`BRIEF`/`FAST`, `PSNR`, thinning, and iterative Lucas–Kanade + TV-L1 optical flow in [the native flow header](../include/skimagexx/registration_flows.hpp#L12). Note that [the stereo data loader](../python/skimagexx/_data_loaders_b.py#L138) supplies reference disparity data, while camera disparity computation and 3-D reprojection remain absent.
- **Estimated CPU C++ scope** (bindings, tests, and four-profile qualification are additional; performance and reuse percentages are unmeasured):
  - **Tiny**: `< 150` new C++ lines
  - **Small**: `150–400` new C++ lines
  - **Medium**: `400–900` new C++ lines
- **Open-license screen**: OpenCV entries have open-source implementations under OpenCV's Apache-2.0 or permissive per-file terms. MATLAB names identify documented mathematical behavior suitable for independent clean-room C++ implementation without MATLAB source or trained weights. Patent-encumbered / OpenCV nonfree algorithms **SURF** and **BM3D** are explicitly excluded. (Source-license screen only; jurisdiction-specific patent clearance is unverified.)
- **Out-of-shortlist notes**: **GrabCut** additionally requires GMM foreground/background mixture fitting and iterative resegmentation once an s–t min-cut solver exists; **general EMD** requires a transportation solver; **BRISQUE** and **NIQE** require identified model parameters for comparable scores ([coverage index](COVERAGE_CHECKLIST.md#L413)).

---

## Candidate Catalog by Mathematical Operator Family (25 Additions)

### 1. Separable Stencils, Pyramids, IIR, and Edge-Preserving Filters

| Missing function | Existing math and required addition | Cost · `1T` / `4T` |
|---|---|---|
| `cv::ximgproc::guidedFilter` / `imguidedfilter` (full resolution) | Two [`uniform_filter1d_into`](../include/skimagexx/uniform_filter.hpp#L13) passes give box means of guide $I$, input $p$, $I^2$, and $Ip$. Fit local slope and intercept, average both, and evaluate; RGB guidance adds a regularized 3×3 solve. Match per-API borders and regularization units. | **Small** · $O(N)$ regardless of radius / rows and columns per pass |
| `cv::ximgproc::jointBilateralFilter` | Factor the weighted accumulation in [`denoise_bilateral_constant_into`](../src/denoise_bilateral.cpp#L155). Compute range weights from a **separate guide** while accumulating source samples; add OpenCV L1 color distance, circular support, and border rules. | **Small** · modest radii, quadratic in radius / independent rows |
| `cv::ximgproc::GradientDericheX` / `GradientDericheY` | Reuse strided-line traversal and worker partitioning from [`spline.cpp`](../src/spline.cpp#L413). Add Deriche's second-order causal/anticausal recurrences, endpoint initialization, and perpendicular smoothing (existing poles are spline-specific). | **Small** · $O(1)$ per pixel / independent lines, ordered per line |
| `cv::calcOpticalFlowFarneback` / `opticalFlowFarneback` | Reuse `reduce_image`, `expand_flow`, `warp`, and 2×2 solve machinery from [`registration_flows.cpp`](../src/registration_flows.cpp#L619). Add Gaussian-weighted quadratic neighborhood polynomial expansion, displacement equations, and Farnebäck's iteration schedule. | **Medium** · multiple passes per pyramid level / rows per iteration |

### 2. Lattice Morphology, Distance, and Component Trees

| Missing function | Existing math and required addition | Cost · `1T` / `4T` |
|---|---|---|
| `cv::morphologyEx(MORPH_HITMISS)` / `bwhitmiss` | Call [`morphology_into`](../include/skimagexx/morphology.hpp#L6) (`binary_erosion`) twice: erode foreground by the required-on footprint and complement by the required-off footprint, then AND. Add ternary footprint, anchor, empty-footprint, and border rules. | **Tiny** · two existing erosions / tiles |
| `imimposemin` | Construct low markers at seed pixels and high markers elsewhere, form the type-aware lower bound against the mask intensity surface, and call [`reconstruction_into`](../include/skimagexx/reconstruction.hpp#L80) by erosion (useful directly before watershed). | **Tiny** · ordered reconstruction / setup and independent images |
| `bwulterode` (2-D Euclidean mode) | Expose nearest-site squared distance already computed on the final axis of [`expand_labels.cpp`](../src/expand_labels.cpp#L85) for background sites, then feed to [`local_extrema_2d_into`](../include/skimagexx/local_extrema.hpp#L16). Add regional-maximum plateau, border, and constant-image rules. | **Tiny** · linear distance passes / parallel lines, ordered plateau walk |
| `cv::MSER::detectRegions` / `detectMSERFeatures` (8-bit grayscale) | Reuse `max_tree_into` and [`max_tree_stages::area`](../src/max_tree_stages.hpp#L29) for bright and dark polarities. Add area-variation scoring across gray levels, maximally stable region selection, and pixel-set emission. | **Small** · ordered tree scans / two polarities and region emission |

### 3. Color, HDR, Demosaicing, and Illumination Correction

| Missing function | Existing math and required addition | Cost · `1T` / `4T` |
|---|---|---|
| `imflatfield(I, sigma)` (unmasked) | Estimate shading with [`gaussian_nd_into`](../include/skimagexx/gaussian_nd.hpp#L13) and apply mean-normalized division; for RGB, adjust HSV Value via [`perceptual_into`](../include/skimagexx/perceptual.hpp#L19) and convert back. Add zero-field and output-cast rules. | **Tiny** · one blur + pointwise normalize / filter lines and pixels |
| `cv::xphoto::GrayworldWB::balanceWhite` | Reduce per-channel sums over pixels passing the saturation threshold to derive channel gains, then reuse [`apply_lut_u8_into` / `apply_lut_u16_into`](../include/skimagexx/pixel_ops.hpp#L10). | **Tiny** · two streaming passes / private sums + parallel LUT apply |
| `cv::demosaicing` (bilinear Bayer-to-RGB/BGR) | Reuse cross, diagonal, and axial stencils expressible via [`correlate_sparse_into`](../include/skimagexx/sparse.hpp#L10). Dispatch by the four Bayer phases, preserve measured samples, and add integer rounding and border rules. | **Tiny** · fixed local stencil / row pairs with a 1-row halo |
| `cv::MergeMertens::process` | Combine [`small_edge_into`](../include/skimagexx/small_edge.hpp#L8) (Laplacian contrast) and `gaussian_nd_into` with five-tap binomial weights. Add saturation and well-exposedness weights, cross-exposure normalization, and Laplacian pyramid collapse ([existing generators](../python/skimagexx/_pyramid_generators.py#L49) use a different residual). | **Small** · linear pyramid work / exposures and rows per level |

### 4. Small Matrices, Geometry, Camera Correction, and Stereo

| Missing function | Existing math and required addition | Cost · `1T` / `4T` |
|---|---|---|
| `cv::reprojectImageTo3D` / `reconstructScene` | Form $(x, y, d, 1)$ per disparity pixel, multiply by supplied $4\times 4$ $Q$, and divide by $W$, reusing [`projective_apply_into`](../include/skimagexx/projective.hpp#L8). Add pixel-origin, zero-$W$, and invalid-disparity rules. | **Tiny** · one mat-vec per pixel / parallel rows |
| `cv::initUndistortRectifyMap` (float maps, 4/5/8 coeffs) | Reuse [`warp_coords_into`](../include/skimagexx/warp.hpp#L11) grid traversal and projective normalization. Map pixels to camera rays, undo rectification, apply radial/rational and tangential distortion, and project back to source coordinates. | **Small** · polynomial eval per pixel / parallel rows |
| `cv::pointPolygonTest(..., measureDist=true)` | Pair inside/outside/boundary sign from [`polygon_label`](../src/polygon.hpp#L13) with minimum closed-contour point-to-segment distance using [`approximate_polygon_distance`](../src/approximate_polygon_simd.hpp#L9), plus closing-edge handling. | **Tiny** · linear in contour edges per query / batch queries |
| `cv::StereoBM::compute` / `disparityBM` (rectified gray) | Per disparity shift, reuse [`channel_op_into`](../include/skimagexx/pixel_ops.hpp#L52) (`absdiff`) and box sums via `integral_image_into` or rolling windows. Add WTA disparity, uniqueness/texture filtering, and subpixel refinement. | **Medium** · pixels × disparities / striped halos |

### 5. Graphs, Geodesics, and Minimum Cuts

| Missing function | Existing math and required addition | Cost · `1T` / `4T` |
|---|---|---|
| `imsegfmm` (2-D positive weights) | Reuse [`graph_paths::Grid`](../src/graph_paths.cpp) and frontier queue machinery. Add multi-axis upwind Eikonal updates, normalization, and arrival-time thresholding (existing MCP relaxes one graph edge at a time). | **Small** · $O(N\log N)$ ordered heap / limited within one front |
| `cv::detail::GraphCutSeamFinder` (`COST_COLOR`) | Use [`graph_paths`](../include/skimagexx/graph_paths.hpp#L87) grid edges on overlap regions for mask terminal and color-difference neighbor capacities, plus a residual s–t max-flow/min-cut solver (existing [`graph_rag.hpp`](../include/skimagexx/graph_rag.hpp#L89) solves normalized spectral cut). | **Medium** · data-dependent solve / parallel edge costs, ordered residual pushes |

### 6. Sparse Linear Algebra, Poisson Editing, and Diffusion

| Missing function | Existing math and required addition | Cost · `1T` / `4T` |
|---|---|---|
| `regionfill` (2-D grayscale mask) | Factor the one-step discrete Laplacian from [`restoration_denoise.cpp`](../src/restoration_denoise.cpp#L825) to assemble $Lu=0$ on masked unknowns with boundary RHS, reusing banded solve or private `solve_cg` from [`random_walker.cpp`](../src/random_walker.cpp#L399). | **Small** · fast on compact holes / independent holes or CG stencil rows |
| `cv::seamlessClone` (`NORMAL_CLONE`) | Compute source/destination gradients and masked divergence via [`tv_chambolle.hpp`](../include/skimagexx/tv_chambolle.hpp#L45), then solve rectangular Dirichlet Poisson directly using DST-I in [vendored PocketFFT](../third_party/pocketfft/pocketfft_openmp.h#L3881). | **Small** · $O(N\log N)$ on ROI / transform lines and channels |
| `imdiffusefilt` / `cv::ximgproc::anisotropicDiffusion` | Reuse `tv_chambolle_gradient_into` and `tv_chambolle_divergence_into` ([`tv_chambolle.hpp`](../include/skimagexx/tv_chambolle.hpp#L45)) for axial fluxes; add per-iteration conductance $c(\lvert\Delta I\rvert)$, diagonal fluxes where specified, and double-buffered steps. | **Small** · SIMD stencil / rows with barrier per step |

### 7. Histograms and Quality Metrics

| Missing function | Existing math and required addition | Cost · `1T` / `4T` |
|---|---|---|
| `cv::calcBackProject` (dense histogram) | Reuse bin indexing and byte LUT logic from `AxisBins` in [`normalized_mutual_information.cpp`](../src/normalized_mutual_information.cpp#L134), gather joint histogram bins, scale, and cast with OpenCV upper-exclusive range rules. | **Small** · single lookup per pixel after binning / parallel rows |
| `cv::quality::QualityGMSD::compute` | Apply 2×2 box average + decimation and Prewitt gradient taps ([`src/image.cpp`](../src/image.cpp#L183)), compute $(2g_1 g_2 + 170)/(g_1^2 + g_2^2 + 170)$, and reduce population standard deviation per channel. | **Tiny** · fixed stencils + reduction / rows and partial reductions |

### 8. Spectral and Patch Transforms

| Missing function | Existing math and required addition | Cost · `1T` / `4T` |
|---|---|---|
| `edgetaper` (2-D) | Reuse [`restoration_extra.cpp`](../src/restoration_extra.cpp#L237) PSF centering + PocketFFT `r2c`/`c2r`, derive edge-taper weights from PSF autocorrelation, and blend via `composite_mask_into`. | **Tiny** · FFT-dominated / transform lines and blend rows |
| `cv::xphoto::dctDenoising` | Use PocketFFT DCT-II/III ([`pocketfft_openmp.h`](../third_party/pocketfft/pocketfft_openmp.h#L3863)), add overlapping patch extraction, hard $3\sigma$ coefficient thresholding, inverse DCT, color decorrelation for RGB, and count-normalized overlap averaging. | **Small** · compute-heavy overlapped patches / parallel patch bands |

---

## Top 15 Highest-Leverage Additions

Ranked by expected practical utility per new native C++ line for the scoped CPU modes above:

| Rank 1–5 | Rank 6–10 | Rank 11–15 |
|---|---|---|
| **1. `imflatfield`** — microscopy shading correction from one blur + division | **6. `GrayworldWB`** — automatic white balance from channel sums + existing LUTs | **11. `imdiffusefilt` / `anisotropicDiffusion`** — edge-preserving smoothing from existing grad/div |
| **2. `guidedFilter` / `imguidedfilter`** — radius-independent edge-preserving smoothing | **7. `pointPolygonTest(..., measureDist=true)`** — subpixel contour signed distance from two existing kernels | **12. `regionfill`** — harmonic hole filling from existing Laplacian + CG |
| **3. Bilinear `demosaicing`** — raw Bayer camera debayering via sparse stencils | **8. `imimposemin`** — marker-controlled minima imposition from one reconstruction | **13. `QualityGMSD`** — model-free perceptual quality metric via Prewitt + std |
| **4. `reprojectImageTo3D` / `reconstructScene`** — disparity-to-3D point clouds via projective kernel | **9. `calcBackProject`** — joint-color histogram backprojection for tracking | **14. `MergeMertens`** — multi-exposure HDR fusion from `small_edge` + binomial Gaussian |
| **5. `bwhitmiss` / `MORPH_HITMISS`** — ternary binary pattern matching from two erosions | **10. `initUndistortRectifyMap`** — reusable camera lens-undistortion maps | **15. `seamlessClone(NORMAL_CLONE)`** — Dirichlet Poisson image blending via grad/div + PocketFFT DST-I |
