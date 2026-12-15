import gc
import numpy as np
import pytest
import slimcv as cv


def _ref_box_2d(arr: np.ndarray, radius: int, mode: str = "nearest") -> np.ndarray:
    pad_mode = "edge" if mode == "nearest" else "symmetric"
    padded = np.pad(arr.astype(np.float64), radius, mode=pad_mode)
    win = 2 * radius + 1
    h, w = arr.shape
    horiz = np.empty((h + 2 * radius, w), dtype=np.float64)
    for x in range(w):
        horiz[:, x] = padded[:, x : x + win].sum(axis=1) / win
    out = np.empty((h, w), dtype=np.float64)
    for y in range(h):
        out[y, :] = horiz[y : y + win, :].sum(axis=0) / win
    return out.astype(np.float32 if arr.dtype == np.float32 else np.float64)


def test_pipeline_dag_ext_all_six_ops():
    rng = np.random.default_rng(123)
    img_f32 = rng.normal(0.5, 0.25, (24, 30)).astype(np.float32)
    other_f32 = rng.uniform(0.1, 1.0, (24, 30)).astype(np.float32)

    p = cv.Pipeline()
    x = p.input()
    b = p.box_filter(x, radius=2, mode="reflect")
    g = p.iir_gaussian(x, sigma=1.8, mode="nearest")
    yy, xx = np.meshgrid(np.arange(24, dtype=np.float32), np.arange(30, dtype=np.float32), indexing="ij")
    r = p.remap(x, yy + 0.25, xx - 0.15, order=1, mode="nearest")
    pe = p.parabolic_envelope(x, scale=0.5, lower=True)
    sat = p.integral(x)
    diff = p.binary_pointwise(b, other_f32, op="sub")
    plan = p.compile(b, g, r, pe, sat, diff)

    out_b, out_g, out_r, out_pe, out_sat, out_diff = plan.run(img_f32)
    np.testing.assert_allclose(out_b, _ref_box_2d(img_f32, 2, "reflect"), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        out_g, cv.filters.gaussian_iir(img_f32, sigma=1.8, order=0, method="yvv"), rtol=1e-5, atol=1e-5
    )
    assert out_r.shape == img_f32.shape and out_r.dtype == np.float32
    assert out_pe.shape == img_f32.shape and out_pe.dtype == np.float32
    np.testing.assert_allclose(out_sat, cv.transform.integral_image(img_f32), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_diff, (out_b.astype(np.float64) - other_f32.astype(np.float64)).astype(np.float32))

    report = plan.explain()
    for name in ("box_filter", "iir_gaussian", "remap", "parabolic_envelope", "integral", "binary_pointwise"):
        assert name in report


def test_pipeline_step_builders_and_run_image_chain():
    core = cv._core
    rng = np.random.default_rng(77)
    img = rng.normal(1.0, 0.3, (18, 22)).astype(np.float64)
    bg = rng.uniform(0.2, 0.8, (18, 22)).astype(np.float64)

    steps = [
        core.pipeline_step_box(radius=1, mode="nearest"),
        core.pipeline_step_binary(bg, op="sub"),
        {"op": "scale", "value": 2.0},
        {"op": "clamp"},
        core.pipeline_step_integral(),
    ]
    res = core.run_image_chain(img, steps)
    ref_box = _ref_box_2d(img, 1, "nearest")
    ref = np.clip((ref_box - bg) * 2.0, 0.0, 1.0)
    ref_sat = cv.transform.integral_image(ref)
    np.testing.assert_allclose(res, ref_sat, rtol=1e-10, atol=1e-10)

    # Strided non-contiguous input works with binary_pointwise
    strided = img[::-1, ::2]
    bg_s = np.ones_like(strided) * 0.25
    res_s = core.run_image_chain(strided, [core.pipeline_step_binary(bg_s, op="mul")])
    np.testing.assert_allclose(res_s, np.ascontiguousarray(strided) * 0.25, rtol=1e-12, atol=1e-12)


def test_aux_lifetime_and_shape_validation():
    core = cv._core
    p = cv.Pipeline()
    x = p.input()
    tmp_other = np.full((12, 16), 3.0, dtype=np.float32)
    tmp_y, tmp_x = np.meshgrid(np.arange(12, dtype=np.float32), np.arange(16, dtype=np.float32), indexing="ij")
    y = p.step(x, core.pipeline_step_remap(tmp_y, tmp_x, order=0, mode="nearest"))
    z = p.binary_pointwise(y, tmp_other, op="div")
    plan = p.compile(z)
    del tmp_other, tmp_y, tmp_x, p
    gc.collect()

    data = np.full((12, 16), 6.0, dtype=np.float32)
    out = plan.run(data)
    np.testing.assert_allclose(out, np.full((12, 16), 2.0, dtype=np.float32))

    with pytest.raises(ValueError):
        plan.run(np.zeros((10, 16), dtype=np.float32))

    out_buf = np.empty((12, 16), dtype=np.float32)
    plan.run_into(out_buf, data)
    np.testing.assert_allclose(out_buf, np.full((12, 16), 2.0, dtype=np.float32))
