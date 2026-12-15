"""End-to-end CPU / CUDA / Vulkan dispatch tests for slimcv.Pipeline Cycle 4 DAG ops."""
from __future__ import annotations

import numpy as np
import pytest

import slimcv as cv


def _compile_all_six_ops(h: int, w: int):
    rng = np.random.default_rng(2026)
    img = rng.normal(0.5, 0.25, (h, w)).astype(np.float32)
    other = rng.uniform(0.15, 1.0, (h, w)).astype(np.float32)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    map_y = yy + np.float32(0.25)
    map_x = xx - np.float32(0.15)

    p = cv.Pipeline()
    x = p.input()
    b = p.box_filter(x, radius=2, mode="reflect")
    g = p.iir_gaussian(x, sigma=1.8, mode="nearest")
    r = p.remap(x, map_y, map_x, order=1, mode="nearest")
    pe = p.parabolic_envelope(x, scale=0.5, lower=True)
    sat = p.integral(x)
    diff = p.binary_pointwise(b, other, op="sub")
    plan = p.compile(b, g, r, pe, sat, diff)
    return img, plan


def _compile_fused_chain():
    p = cv.Pipeline()
    x = p.input()
    y = p.greater(p.sobel(p.box_filter(p.rgb2gray(x), radius=2, mode="reflect")), 0.08)
    return p.compile(y)


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
def test_pipeline_all_six_ops_dispatch(backend: str, monkeypatch: pytest.MonkeyPatch):
    h, w = 28, 36
    img, plan = _compile_all_six_ops(h, w)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    cpu_outs = plan.run(img)
    assert "backend=cpu" in plan.explain()

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", backend)
    if not cv.gpu_available():
        pytest.skip(f"{backend} backend not available on this build/host")

    gpu_outs = plan.run(img)
    report = plan.explain()
    assert f"backend={backend}" in report and "cuda fallback" not in report

    for idx, (got, ref) in enumerate(zip(gpu_outs, cpu_outs, strict=True)):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        tol = 1e-9 if ref.dtype == np.float64 else 1e-4
        np.testing.assert_allclose(got, ref, rtol=tol, atol=tol, err_msg=f"op index {idx} diverged on {backend}")


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
def test_pipeline_fused_rgb_box_sobel_greater(backend: str, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(77)
    rgb = rng.normal(0.4, 0.3, (33, 41, 3)).astype(np.float32)
    plan = _compile_fused_chain()

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref = plan.run(rgb)
    assert "backend=cpu" in plan.explain()

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", backend)
    if not cv.gpu_available():
        pytest.skip(f"{backend} backend not available on this build/host")

    got = plan.run(rgb)
    report = plan.explain()
    assert f"backend={backend}" in report and "cuda fallback" not in report
    assert got.dtype == np.bool_ and got.shape == ref.shape
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
def test_pipeline_graceful_cpu_fallback(backend: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", backend)
    if not cv.gpu_available():
        pytest.skip(f"{backend} backend not available on this build/host")

    # 1. Higher-order remap (order=3) falls back cleanly to CPU
    img = np.arange(16 * 20, dtype=np.float32).reshape(16, 20)
    yy, xx = np.meshgrid(np.arange(16, dtype=np.float32), np.arange(20, dtype=np.float32), indexing="ij")
    p = cv.Pipeline()
    x = p.input()
    plan_cubic = p.compile(p.remap(x, yy + 0.1, xx + 0.1, order=3, mode="nearest"))
    out_cubic = plan_cubic.run(img)
    assert "backend=cpu" in plan_cubic.explain()

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref_cubic = plan_cubic.run(img)
    np.testing.assert_allclose(out_cubic, ref_cubic, rtol=1e-6, atol=1e-6)

    # 2. NaN input/output declines GPU and falls back to CPU
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", backend)
    img_nan = img.copy()
    img_nan[3, 5] = np.nan
    p2 = cv.Pipeline()
    x2 = p2.input()
    plan_box = p2.compile(p2.box_filter(x2, radius=1, mode="nearest"))
    out_nan = plan_box.run(img_nan)
    assert "cuda fallback" in plan_box.explain()
    assert np.isnan(out_nan[3, 5])

    # 3. 3D rank (>2) falls back cleanly on Vulkan
    if backend == "vulkan":
        vol = np.ones((3, 6, 8), dtype=np.float32)
        out_3d = plan_box.run(vol)
        assert "backend=cpu" in plan_box.explain()
        np.testing.assert_allclose(out_3d, vol, rtol=1e-6, atol=1e-6)


def test_pipeline_auto_cost_threshold(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cuda")
    if not cv.gpu_available():
        pytest.skip("CUDA backend not available for auto cost-model threshold test")

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "auto")
    p = cv.Pipeline()
    x = p.input()
    plan = p.compile(p.iir_gaussian(x, sigma=2.5))

    small = np.random.default_rng(1).random((64, 256), dtype=np.float32)  # 16384 < 262144
    out_small = plan.run(small)
    rep_small = plan.explain()
    assert "backend=cpu" in rep_small and "cuda_payload_bytes=" not in rep_small

    large = np.random.default_rng(2).random((512, 512), dtype=np.float32)  # 262144 >= 262144
    out_large = plan.run(large)
    rep_large = plan.explain()
    assert "cuda_payload_bytes=" in rep_large

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    np.testing.assert_allclose(out_small, plan.run(small), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_large, plan.run(large), rtol=1e-5, atol=1e-5)
