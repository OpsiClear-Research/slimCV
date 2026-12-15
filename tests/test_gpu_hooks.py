"""Parity and fallback tests for SlimCV high-level CUDA dispatch hooks."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

import slimcv as cv


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("mode", ["constant", "reflect", "nearest", "mirror"])
def test_remap_cpu_cuda_parity(monkeypatch, dtype, order, mode):
    rng = np.random.default_rng(11)
    img = rng.normal(size=(37, 43, 3)).astype(dtype)
    yy, xx = np.meshgrid(
        np.linspace(-2.0, 38.0, 41, dtype=np.float32),
        np.linspace(-2.0, 44.0, 47, dtype=np.float32),
        indexing="ij",
    )

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref = cv.transform.remap(img, yy, xx, order=order, mode=mode, cval=-1.5)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cuda")
    got = cv.transform.remap(img, yy, xx, order=order, mode=mode, cval=-1.5)

    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


def test_remap_large_auto_and_u8(monkeypatch):
    rng = np.random.default_rng(12)
    img = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 255.0, 512, dtype=np.float32),
        np.linspace(0.0, 255.0, 512, dtype=np.float32),
        indexing="ij",
    )

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref = cv.transform.remap(img, yy, xx, order=0, mode="reflect")

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "auto")
    got = cv.transform.remap(img, yy, xx, order=0, mode="reflect")
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("metric", ["l2", "l2_sq"])
def test_knn_match_float32_parity(monkeypatch, metric):
    rng = np.random.default_rng(21)
    q = rng.normal(size=(41, 24)).astype(np.float32)
    db = rng.normal(size=(67, 24)).astype(np.float32)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref_idx, ref_dist = cv.spatial.knn_match(q, db, k=5, metric=metric)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cuda")
    got_idx, got_dist = cv.spatial.knn_match(q, db, k=5, metric=metric)

    np.testing.assert_array_equal(got_idx, ref_idx)
    np.testing.assert_allclose(got_dist, ref_dist, rtol=1e-4, atol=1e-4)


def test_knn_match_hamming_and_fallback_parity(monkeypatch):
    rng = np.random.default_rng(22)
    q_u8 = rng.integers(0, 256, size=(37, 32), dtype=np.uint8)
    db_u8 = rng.integers(0, 256, size=(59, 32), dtype=np.uint8)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref_idx, ref_dist = cv.spatial.knn_match(q_u8, db_u8, k=4, metric="hamming")

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cuda")
    got_idx, got_dist = cv.spatial.knn_match(q_u8, db_u8, k=4, metric="hamming")
    np.testing.assert_array_equal(got_idx, ref_idx)
    np.testing.assert_array_equal(got_dist, ref_dist)

    # k > 64 falls back cleanly to CPU
    q_f32 = rng.normal(size=(12, 16)).astype(np.float32)
    db_f32 = rng.normal(size=(80, 16)).astype(np.float32)
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref_i70, ref_d70 = cv.spatial.knn_match(q_f32, db_f32, k=70, metric="l2")
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cuda")
    got_i70, got_d70 = cv.spatial.knn_match(q_f32, db_f32, k=70, metric="l2")
    np.testing.assert_array_equal(got_i70, ref_i70)
    np.testing.assert_allclose(got_d70, ref_d70, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["sgm_8path", "sgm_5path", "sgm_4path"])
def test_stereo_sgm_parity(monkeypatch, mode):
    rng = np.random.default_rng(31)
    left = rng.integers(0, 256, size=(48, 64), dtype=np.uint8)
    right = np.roll(left, shift=4, axis=1)
    right[:, :4] = left[:, :4]

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref = cv.calib3d.stereo_sgm(left, right, num_disparities=16, mode=mode)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cuda")
    got = cv.calib3d.stereo_sgm(left, right, num_disparities=16, mode=mode)

    np.testing.assert_array_equal(got, ref)


def test_edt_and_parabolic_envelope_parity(monkeypatch):
    rng = np.random.default_rng(41)
    mask = (rng.random((43, 59)) > 0.05).astype(np.uint8)
    mask[20, 30] = 0

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref_edt = cv.morphology.distance_transform_edt(mask, sampling=(1.25, 0.75))
    ref_ero = cv.morphology.parabolic_erosion(mask.astype(np.float64), scale=0.5, sampling=(1.0, 1.5))

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cuda")
    got_edt = cv.morphology.distance_transform_edt(mask, sampling=(1.25, 0.75))
    got_ero = cv.morphology.parabolic_erosion(mask.astype(np.float64), scale=0.5, sampling=(1.0, 1.5))

    np.testing.assert_allclose(got_edt, ref_edt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_ero, ref_ero, rtol=1e-12, atol=1e-12)

    # Large auto-threshold EDT
    large_mask = (rng.random((512, 512)) > 0.02).astype(np.uint8)
    large_mask[0, 0] = 0
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref_large = cv.morphology.distance_transform_edt(large_mask)
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "auto")
    got_large = cv.morphology.distance_transform_edt(large_mask)
    np.testing.assert_allclose(got_large, ref_large, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", ["normal", "mixed"])
def test_poisson_blend_parity(monkeypatch, method):
    h, w = 48, 56
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    src = np.stack([
        np.sin(0.08 * xx + 0.04 * yy),
        np.cos(0.05 * xx - 0.06 * yy),
        0.5 + 0.2 * np.sin(0.03 * xx),
    ], axis=-1).astype(np.float64)
    dst = np.full((h, w, 3), 0.4, dtype=np.float64)
    mask = (((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2) <= (min(h, w) * 0.35) ** 2).astype(np.uint8)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref = cv.restoration.poisson_blend(src, dst, mask, method=method)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cuda")
    got = cv.restoration.poisson_blend(src, dst, mask, method=method)

    np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-8)


def test_gpu_hooks_native_executable_if_built():
    exe = shutil.which("test_gpu_hooks_native")
    if exe is None:
        pytest.skip("test_gpu_hooks_native not on PATH")
    proc = subprocess.run([exe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"native hook test failed:\n{proc.stdout}\n{proc.stderr}"
