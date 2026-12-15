"""Regression tests for Phase A.4 bug fixes, parity, and parallelization."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import slimcv as cv
from slimcv import _core, feature, measure, morphology, registration, restoration, transform

try:
    import skimage
    from skimage import feature as sk_feature
    from skimage import measure as sk_measure
    from skimage import registration as sk_reg
    from skimage import restoration as sk_rest
except ModuleNotFoundError:
    skimage = sk_feature = sk_measure = sk_reg = sk_rest = None


# 1. EssentialMatrixTransform & FundamentalMatrixTransform
def test_epipolar_dimensionality_and_epipole_residuals():
    for cls in (transform.FundamentalMatrixTransform, transform.EssentialMatrixTransform):
        model = cls.identity()
        assert model.dimensionality == 2

    # Exact epipole hit at (0, 0) -> Sampson denominator is 0; must return 0.0, not throw/NaN.
    matrix = np.diag([1.0, 1.0, 0.0])
    for cls in (transform.FundamentalMatrixTransform, transform.EssentialMatrixTransform):
        model = cls(matrix=matrix)
        src = np.array([[0.0, 0.0], [1.0, 2.0]])
        dst = np.array([[0.0, 0.0], [2.0, 1.0]])
        res = model.residuals(src, dst)
        assert res.shape == (2,)
        assert np.isfinite(res).all()
        assert res[0] == 0.0
        assert res[1] > 0.0


# 2. optical_flow_ilk per-pixel singularity & OpenMP parity
def test_optical_flow_ilk_no_python_fallback_on_straight_edge(monkeypatch):
    def forbid_solve(*args, **kwargs):
        raise AssertionError("optical_flow_ilk fell back to Python np.linalg.solve")

    monkeypatch.setattr(np.linalg, "solve", forbid_solve)

    # Pure straight diagonal step edge + well-conditioned textured image:
    # C++ handles singular aperture pixels locally without falling back to Python.
    y, x = np.indices((64, 64), dtype=np.float64)
    ref_edge = ((x + y) > 64).astype(np.float64)
    mov_edge = ((x + y) > 65).astype(np.float64)
    flow_edge = registration.optical_flow_ilk(ref_edge, mov_edge, dtype=np.float64)
    assert flow_edge.shape == (2, 64, 64)
    assert np.isfinite(flow_edge).all()

    rng = np.random.default_rng(42)
    ref_tex = np.sin(0.2 * x) * np.cos(0.15 * y) + 0.1 * rng.random((64, 64))
    mov_tex = np.roll(ref_tex, 1, axis=1)
    flow_tex = registration.optical_flow_ilk(ref_tex, mov_tex, dtype=np.float64)
    assert flow_tex.shape == (2, 64, 64)
    assert np.isfinite(flow_tex).all()

    if sk_reg is not None:
        monkeypatch.undo()
        assert_allclose(flow_tex, sk_reg.optical_flow_ilk(ref_tex, mov_tex, dtype=np.float64), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gaussian", [False, True])
def test_optical_flow_ilk_worker_parity(dtype, gaussian):
    rng = np.random.default_rng(19)
    ref = rng.random((200, 220)).astype(dtype)
    mov = np.roll(ref, 1, axis=1)
    prev = cv.get_num_threads()
    try:
        cv.set_num_threads(1)
        one = registration.optical_flow_ilk(ref, mov, radius=5, num_warp=2, gaussian=gaussian, dtype=dtype)
        cv.set_num_threads(4)
        four = registration.optical_flow_ilk(ref, mov, radius=5, num_warp=2, gaussian=gaussian, dtype=dtype)
    finally:
        cv.set_num_threads(prev)
    assert_array_equal(four, one)


# 3. marching_cubes parallel slabs & spacing + indexed mesh_surface_area
@pytest.mark.parametrize("method", ["lewiner", "lorensen"])
@pytest.mark.parametrize("allow_degenerate", [True, False])
def test_marching_cubes_parallel_slab_parity_and_anisotropic_spacing(method, allow_degenerate):
    z, y, x = np.ogrid[-16:17, -15:16, -14:15]
    vol = (0.5 * z * z + y * y + 1.5 * x * x).astype(np.float32)
    spacing = (0.5, 2.0, 1.25)
    prev = cv.get_num_threads()
    try:
        cv.set_num_threads(1)
        one = measure.marching_cubes(vol, 40.0, spacing=spacing, method=method, allow_degenerate=allow_degenerate)
        cv.set_num_threads(4)
        four = measure.marching_cubes(vol, 40.0, spacing=spacing, method=method, allow_degenerate=allow_degenerate)
    finally:
        cv.set_num_threads(prev)
    for a, b in zip(one, four):
        assert_array_equal(a, b)
    if sk_measure is not None:
        expected = sk_measure.marching_cubes(
            vol, 40.0, spacing=spacing, method=method, allow_degenerate=allow_degenerate
        )
        for a, e in zip(four, expected):
            assert a.dtype == e.dtype
            assert_array_equal(a, e)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mesh_surface_area_indexed_vectorized(dtype):
    verts = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]], dtype=dtype)
    # 5000 triangles of area 6.0 -> total area = 30000.0
    faces = np.tile(np.array([[0, 1, 2]], dtype=np.int32), (5000, 1))
    prev = cv.get_num_threads()
    try:
        cv.set_num_threads(1)
        a1 = measure.mesh_surface_area(verts, faces)
        cv.set_num_threads(4)
        a4 = measure.mesh_surface_area(verts, faces)
    finally:
        cv.set_num_threads(prev)
    assert a1.dtype == np.dtype(dtype)
    assert_allclose(a1, 30000.0, rtol=1e-5)
    assert_allclose(a4, 30000.0, rtol=1e-5)


# 4. unwrap_phase (>1M pixels) & restoration integer/readonly/strided inputs
def test_unwrap_phase_large_volume_exceeding_1m_pixels():
    # 1024 x 1024 = 1,048,576 > 1,000,000
    y, x = np.indices((1024, 1024), dtype=np.float64)
    true_phase = 0.02 * x + 0.03 * y
    wrapped = (true_phase + np.pi) % (2 * np.pi) - np.pi
    unwrapped = restoration.unwrap_phase(wrapped)
    assert unwrapped.dtype == np.float64
    assert unwrapped.shape == wrapped.shape
    diff = unwrapped - true_phase
    # Constant multiple of 2*pi offset
    assert_allclose(diff - diff[0, 0], 0.0, atol=1e-10)


@pytest.mark.parametrize("kind", ["readonly", "strided", "uint8", "int16"])
def test_restoration_accepts_readonly_strided_and_integer_inputs(kind):
    rng = np.random.default_rng(77)
    base = rng.random((24, 28))
    if kind == "readonly":
        img = base.copy()
        img.flags.writeable = False
    elif kind == "strided":
        img = base[:, ::-1]
    elif kind == "uint8":
        img = (base * 200).astype(np.uint8)
    else:
        img = ((base - 0.5) * 2000).astype(np.int16)

    mask = np.zeros(img.shape, dtype=bool)
    mask[5:8, 6:9] = True
    mask.flags.writeable = False
    psf = np.full((3, 3), 1.0 / 9.0, dtype=np.float64)

    out_nlm = restoration.denoise_nl_means(img, patch_size=3, patch_distance=2)
    out_wav = restoration.denoise_wavelet(img, sigma=0.05)
    sig = restoration.estimate_sigma(img)
    out_inp = restoration.inpaint_biharmonic(img, mask)
    rl_img = np.abs(img) if kind == "int16" else img
    out_rl = restoration.richardson_lucy(rl_img, psf, num_iter=2)
    phase_in = ((img.astype(np.float64) % 5.0) - 2.5)
    if kind == "readonly":
        phase_in.flags.writeable = False
    elif kind == "strided":
        phase_in = phase_in[:, ::-1]
    out_unw = restoration.unwrap_phase(phase_in)

    for arr in (out_nlm, out_wav, out_inp, out_rl, out_unw):
        assert arr.shape == img.shape
        assert arr.dtype == np.float64
        assert np.isfinite(arr).all()
    assert np.isfinite(sig)

    if sk_rest is not None:
        img_w = np.array(img, copy=True)
        mask_w = np.array(mask, copy=True)
        rl_w = np.array(rl_img, copy=True)
        assert_allclose(out_nlm, sk_rest.denoise_nl_means(img_w, patch_size=3, patch_distance=2), rtol=1e-6, atol=1e-6)
        assert_allclose(out_inp, sk_rest.inpaint_biharmonic(img_w, mask_w), rtol=1e-6, atol=1e-6)
        assert_allclose(out_rl, sk_rest.richardson_lucy(rl_w, psf, num_iter=2), rtol=1e-6, atol=1e-6)
        exp_unw = sk_rest.unwrap_phase(np.array(phase_in, copy=True))
        wrapped_diff = np.angle(np.exp(1j * (out_unw - exp_unw)))
        assert_allclose(wrapped_diff, 0.0, atol=1e-12)


# 5. match_template 3D C++ dispatch, parallel parity & match_template_metric
def test_match_template_3d_dispatches_to_cpp_and_matches_reference(monkeypatch):
    def forbid_py_fft(*args, **kwargs):
        raise AssertionError("3D match_template fell back to Python _core.fft_r2c")

    monkeypatch.setattr(_core, "fft_r2c", forbid_py_fft)
    rng = np.random.default_rng(101)
    vol = rng.normal(size=(18, 20, 22))
    tmpl = vol[4:10, 5:11, 6:12].copy()
    got = feature.match_template(vol, tmpl, pad_input=True, mode="reflect")
    assert got.shape == vol.shape
    assert np.unravel_index(got.argmax(), got.shape) == (4 + 3, 5 + 3, 6 + 3)
    if sk_feature is not None:
        monkeypatch.undo()
        assert_allclose(got, sk_feature.match_template(vol, tmpl, pad_input=True, mode="reflect"), atol=1e-12)


def test_match_template_2d_worker_parity():
    rng = np.random.default_rng(202)
    img = rng.normal(size=(260, 280)).astype(np.float32)
    tmpl = img[40:55, 60:77].copy()
    prev = cv.get_num_threads()
    try:
        cv.set_num_threads(1)
        one = feature.match_template(img, tmpl, pad_input=True)
        cv.set_num_threads(4)
        four = feature.match_template(img, tmpl, pad_input=True)
    finally:
        cv.set_num_threads(prev)
    assert_array_equal(four, one)


def test_match_template_metric_all_modes_and_mask():
    fn = getattr(feature, "match_template_metric", None)
    if fn is None:
        pytest.skip("match_template_metric not yet exported on feature")
    rng = np.random.default_rng(303)
    img = rng.normal(size=(20, 24))
    tmpl = img[5:10, 7:13].copy()
    mask = np.ones_like(tmpl)
    mask[0, 0] = 0.0
    mask[-1, -1] = 0.0

    # Brute-force reference for masked metrics
    windows = np.lib.stride_tricks.sliding_window_view(img, tmpl.shape)
    w = mask * mask
    w_sum = w.sum()
    t_mean = (w * tmpl).sum() / w_sum
    t_c = tmpl - t_mean
    s_wt2 = (w * tmpl * tmpl).sum()
    s_wi2 = (windows * windows * w).sum(axis=(2, 3))
    s_wti = (windows * tmpl * w).sum(axis=(2, 3))
    s_wi = (windows * w).sum(axis=(2, 3))

    refs = {
        "sqdiff": np.maximum(s_wi2 - 2.0 * s_wti + s_wt2, 0.0),
        "sqdiff_normed": np.maximum(s_wi2 - 2.0 * s_wti + s_wt2, 0.0) / np.sqrt(s_wi2 * s_wt2),
        "ccorr": s_wti,
        "ccorr_normed": s_wti / np.sqrt(s_wi2 * s_wt2),
        "ccoeff": ((windows - s_wi[..., None, None] / w_sum) * t_c * w).sum(axis=(2, 3)),
        "ccoeff_normed": (
            ((windows - s_wi[..., None, None] / w_sum) * t_c * w).sum(axis=(2, 3))
            / np.sqrt(np.maximum(s_wi2 - s_wi * s_wi / w_sum, 0.0) * (w * t_c * t_c).sum())
        ),
    }
    for metric, expected in refs.items():
        got = fn(img, tmpl, metric=metric, mask=mask)
        assert_allclose(got, expected, atol=1e-11, rtol=1e-11)


# 6. canny 8-connected parallel hysteresis parity
def test_canny_diagonal_8connectivity_and_worker_parity():
    # Diagonal line edge tests 8-connectivity across strip boundaries
    img = np.zeros((256, 256), dtype=np.float64)
    for k in range(20, 236):
        img[k, k:] = 1.0
    img[120:140, 118:142] += 0.3  # varies gradient along the diagonal
    prev = cv.get_num_threads()
    try:
        cv.set_num_threads(1)
        one = feature.canny(img, sigma=1.0, low_threshold=0.05, high_threshold=0.25)
        cv.set_num_threads(4)
        four = feature.canny(img, sigma=1.0, low_threshold=0.05, high_threshold=0.25)
    finally:
        cv.set_num_threads(prev)
    assert_array_equal(four, one)
    assert np.any(one)
    if sk_feature is not None:
        expected = sk_feature.canny(img, sigma=1.0, low_threshold=0.05, high_threshold=0.25)
        assert_array_equal(four, expected)


# 7. max_tree & components union-by-rank correctness on long chains
def test_max_tree_and_components_union_by_rank_chains():
    # Long 1D serpentine / monotone chain
    n = 4096
    chain = np.arange(n, dtype=np.int32).reshape(64, 64)
    chain[1::2] = chain[1::2, ::-1]
    parent, order = morphology.max_tree(chain, connectivity=1)
    assert parent.shape == chain.shape
    assert order.shape == (n,)
    assert parent.ravel()[order[0]] == order[0]

    # Serpentine connected component in 2D
    maze = np.zeros((65, 65), dtype=bool)
    for r in range(0, 65, 2):
        maze[r, :] = True
        if r + 1 < 65:
            maze[r + 1, -1 if (r // 2) % 2 == 0 else 0] = True
    labels, count = measure.label(maze, connectivity=1, return_num=True)
    assert count == 1
    assert np.all(labels[maze] == 1)


# 8. learn_gmm C++ Elkan k-means initialization
def test_learn_gmm_elkan_kmeans_parity():
    rng = np.random.default_rng(505)
    X = np.vstack([rng.normal(c, 0.5, (150, 8)) for c in (-4.0, 0.0, 4.0, 8.0)])
    model = feature.learn_gmm(
        X, n_modes=4, gm_args={"covariance_type": "diag", "init_params": "kmeans", "random_state": 17}
    )
    assert model.means_.shape == (4, 8)
    assert_allclose(model.weights_.sum(), 1.0)
    try:
        from sklearn.mixture import GaussianMixture
    except ModuleNotFoundError:
        return
    expected = GaussianMixture(
        n_components=4, covariance_type="diag", init_params="kmeans", random_state=17
    ).fit(X)
    assert model.n_iter_ == expected.n_iter_
    assert model.converged_ == expected.converged_
    assert_allclose(model.means_, expected.means_, atol=2e-12)
    assert_allclose(model.covariances_, expected.covariances_, atol=2e-12)
