"""Generate reference outputs from Python slimcv for WASM numerical parity verification."""
import json
import pathlib
import numpy as np
import slimcv as sx

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent / "py_reference.json"

def to_rec(arr):
    a = np.asarray(arr)
    if np.iscomplexobj(a):
        return {
            "shape": list(a.shape),
            "dtype": "complex128" if a.dtype == np.complex128 else "complex64",
            "real": np.real(a).astype(np.float64).ravel().tolist(),
            "imag": np.imag(a).astype(np.float64).ravel().tolist(),
        }
    dt = "bool" if a.dtype == np.bool_ else str(a.dtype)
    vals = a.astype(np.float64).ravel().tolist() if a.dtype.kind == "f" else a.astype(np.int64).ravel().tolist()
    return {"shape": list(a.shape), "dtype": dt, "data": vals}

rng = np.random.default_rng(42)
img_u8 = (np.arange(16 * 16, dtype=np.uint8).reshape(16, 16) * 13 + 7).astype(np.uint8)
img_f64 = np.linspace(0.05, 0.95, 16 * 16, dtype=np.float64).reshape(16, 16)
img_f64 += 0.1 * np.sin(np.arange(16)[:, None] * 0.5 + np.arange(16)[None, :] * 0.3)
rgb_u8 = np.stack([img_u8, np.roll(img_u8, 3, axis=0), np.roll(img_u8, 5, axis=1)], axis=-1)
rgb_f64 = rgb_u8.astype(np.float64) / 255.0

bin_img = np.zeros((16, 16), dtype=bool)
bin_img[3:13, 3:13] = True
bin_img[6:10, 6:10] = False
bin_img[1, 1] = True

labels_a = np.zeros((16, 16), dtype=np.int32)
labels_a[2:8, 2:8] = 1
labels_a[8:14, 8:14] = 2

labels_b = np.zeros((16, 16), dtype=np.int32)
labels_b[2:9, 2:7] = 1
labels_b[7:14, 7:14] = 2

ref = {}

# color
ref["color.rgb2gray_u8"] = to_rec(sx.color.rgb2gray(rgb_u8))
ref["color.rgb2hsv"] = to_rec(sx.color.rgb2hsv(rgb_f64))
ref["color.rgb2lab"] = to_rec(sx.color.rgb2lab(rgb_f64))
ref["color.deltaE_cie76"] = to_rec(sx.color.deltaE_cie76(sx.color.rgb2lab(rgb_f64), sx.color.rgb2lab(np.roll(rgb_f64, 1, axis=0))))

# exposure
ref["exposure.adjust_gamma"] = to_rec(sx.exposure.adjust_gamma(img_f64, gamma=1.7, gain=0.9))
ref["exposure.equalize_hist"] = to_rec(sx.exposure.equalize_hist(img_u8))
ref["exposure.match_histograms"] = to_rec(sx.exposure.match_histograms(img_f64, np.square(img_f64)))

# filters & rank
ref["filters.gaussian"] = to_rec(sx.filters.gaussian(img_f64, sigma=1.2, mode="reflect"))
ref["filters.sobel"] = to_rec(sx.filters.sobel(img_f64))
ref["filters.threshold_otsu"] = float(sx.filters.threshold_otsu(img_u8))
ref["filters.rank.median"] = to_rec(sx.filters.rank.median(img_u8, sx.morphology.disk(1)))

# morphology
ref["morphology.disk_3"] = to_rec(sx.morphology.disk(3))
ref["morphology.binary_erosion"] = to_rec(sx.morphology.binary_erosion(bin_img, sx.morphology.disk(1)))
ref["morphology.skeletonize"] = to_rec(sx.morphology.skeletonize(bin_img))

# draw
rr, cc = sx.draw.line(1, 2, 10, 14)
ref["draw.line"] = {"rr": rr.tolist(), "cc": cc.tolist()}
d_rr, d_cc = sx.draw.disk((8, 8), 4.0, shape=(16, 16))
ref["draw.disk"] = {"rr": d_rr.tolist(), "cc": d_cc.tolist()}

# measure
lbl, num = sx.measure.label(bin_img, return_num=True)
ref["measure.label"] = {"num": int(num), "labels": to_rec(lbl)}
ref["measure.euler_number"] = int(sx.measure.euler_number(bin_img, connectivity=2))
ref["measure.shannon_entropy"] = float(sx.measure.shannon_entropy(img_u8))
ref["measure.moments"] = to_rec(sx.measure.moments(img_f64, order=2))

# metrics
img_noisy = np.clip(img_f64 + 0.05 * np.cos(img_f64 * 10.0), 0.0, 1.0)
ref["metrics.mean_squared_error"] = float(sx.metrics.mean_squared_error(img_f64, img_noisy))
ref["metrics.peak_signal_noise_ratio"] = float(sx.metrics.peak_signal_noise_ratio(img_f64, img_noisy, data_range=1.0))
ref["metrics.structural_similarity"] = float(sx.metrics.structural_similarity(img_f64, img_noisy, data_range=1.0))
ref["metrics.hausdorff_distance"] = float(sx.metrics.hausdorff_distance(bin_img, sx.morphology.binary_dilation(bin_img, sx.morphology.disk(1))))

# segmentation
markers = np.zeros((16, 16), dtype=np.int32)
markers[0, 0] = 1
markers[8, 8] = 2
ref["segmentation.watershed"] = to_rec(sx.segmentation.watershed(sx.filters.sobel(img_f64), markers=markers))
ref["segmentation.slic"] = to_rec(sx.segmentation.slic(rgb_f64, n_segments=8, compactness=5.0, start_label=1))
ref["segmentation.felzenszwalb"] = to_rec(sx.segmentation.felzenszwalb(rgb_f64, scale=50, sigma=0.5, min_size=10))

# transform
ref["transform.resize"] = to_rec(sx.transform.resize(img_f64, (10, 12), order=1, mode="reflect", anti_aliasing=False))
ref["transform.radon"] = to_rec(sx.transform.radon(img_f64, theta=np.array([0.0, 45.0, 90.0]), circle=False))
hspace, angles, dists = sx.transform.hough_line((sx.filters.sobel(img_f64) > 0.1))
ref["transform.hough_line_sum"] = int(np.sum(hspace))

# restoration
ref["restoration.denoise_tv_chambolle"] = to_rec(sx.restoration.denoise_tv_chambolle(img_noisy, weight=0.1, eps=1e-4, max_num_iter=50))
ref["restoration.denoise_bilateral"] = to_rec(sx.restoration.denoise_bilateral(img_noisy, sigma_color=0.1, sigma_spatial=1.5))

# registration
shifted = np.roll(np.roll(img_f64, 2, axis=0), -3, axis=1)
shift, err, diffphase = sx.registration.phase_cross_correlation(img_f64, shifted, normalization=None)
ref["registration.phase_cross_correlation"] = {"shift": [float(x) for x in shift], "error": float(err)}
flow = sx.registration.optical_flow_ilk(img_f64, shifted, radius=3)
ref["registration.optical_flow_ilk"] = to_rec(flow)

# feature
ref["feature.canny"] = to_rec(sx.feature.canny(img_f64, sigma=1.0))
ref["feature.corner_harris"] = to_rec(sx.feature.corner_harris(img_f64))
ref["feature.local_binary_pattern"] = to_rec(sx.feature.local_binary_pattern(img_u8, 8, 1, method="uniform"))

# graph
costs = np.ones((16, 16), dtype=np.float64) + img_f64
indices, weight = sx.graph.route_through_array(costs, [0, 0], [15, 15], fully_connected=True, geometric=True)
ref["graph.route_through_array"] = {"weight": float(weight), "len": len(indices)}
ref["graph.shortest_path_sum"] = float(np.sum(sx.graph.shortest_path(np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 2.0]], dtype=np.float64), reach=1)[0]))

# util
ref["util.invert"] = to_rec(sx.util.invert(img_u8))
ref["util.img_as_float64"] = to_rec(sx.util.img_as_float64(img_u8))
ref["util.crop"] = to_rec(sx.util.crop(img_f64, ((2, 3), (1, 4))))

# data
ref["data.checkerboard"] = to_rec(sx.data.checkerboard())
ref["data.shepp_logan_phantom"] = to_rec(sx.data.shepp_logan_phantom()[:32, :32])
ref["data.camera_corner"] = to_rec(sx.data.camera()[:16, :16])

# io (Netpbm memory encode/decode)
OUT.write_text(json.dumps(ref), encoding="utf-8")
print("WROTE_PY_REFERENCE:", OUT, len(ref))
