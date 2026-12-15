"""Tests for high-level GPU hook parity under SLIMCV_PIPELINE_BACKEND=vulkan."""
import numpy as np
import pytest
import slimcv


def test_vulkan_remap_parity(monkeypatch):
    rng = np.random.default_rng(101)
    img_f32 = rng.uniform(0.0, 255.0, size=(32, 40, 3)).astype(np.float32)
    img_u8 = rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
    yy, xx = np.meshgrid(
        np.linspace(-2.0, 33.0, 28, dtype=np.float32),
        np.linspace(-1.5, 41.0, 36, dtype=np.float32),
        indexing="ij",
    )

    for order in (0, 1):
        for mode in ("constant", "reflect", "nearest"):
            monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
            ref_f32 = slimcv.transform.remap(img_f32, yy, xx, order=order, mode=mode, cval=3.5)
            ref_u8 = slimcv.transform.remap(img_u8, yy, xx, order=order, mode=mode, cval=10.0)

            monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "vulkan")
            vk_f32 = slimcv.transform.remap(img_f32, yy, xx, order=order, mode=mode, cval=3.5)
            vk_u8 = slimcv.transform.remap(img_u8, yy, xx, order=order, mode=mode, cval=10.0)

            assert np.allclose(vk_f32, ref_f32, atol=1e-3, rtol=1e-4)
            assert np.max(np.abs(vk_u8.astype(np.int32) - ref_u8.astype(np.int32))) <= 1


def test_vulkan_parabolic_morphology_parity(monkeypatch):
    rng = np.random.default_rng(202)
    img = rng.normal(0.0, 2.0, size=(32, 48)).astype(np.float64)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ero_cpu = slimcv.morphology.parabolic_erosion(img, scale=0.6)
    dil_cpu = slimcv.morphology.parabolic_dilation(img, scale=0.6)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "vulkan")
    ero_vk = slimcv.morphology.parabolic_erosion(img, scale=0.6)
    dil_vk = slimcv.morphology.parabolic_dilation(img, scale=0.6)

    assert np.allclose(ero_vk, ero_cpu, atol=1e-10)
    assert np.allclose(dil_vk, dil_cpu, atol=1e-10)


def test_vulkan_knn_match_parity(monkeypatch):
    rng = np.random.default_rng(303)
    qf = rng.normal(size=(40, 29)).astype(np.float32)
    dbf = rng.normal(size=(64, 29)).astype(np.float32)

    for metric in ("l2", "l2_sq"):
        monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
        idx_cpu, dist_cpu = slimcv.spatial.knn_match(qf, dbf, k=5, metric=metric)

        monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "vulkan")
        idx_vk, dist_vk = slimcv.spatial.knn_match(qf, dbf, k=5, metric=metric)

        assert np.array_equal(idx_vk, idx_cpu)
        assert np.allclose(dist_vk, dist_cpu, atol=1e-4, rtol=1e-4)

    for dim in (13, 32):
        qu = rng.integers(0, 256, size=(35, dim), dtype=np.uint8)
        dbu = rng.integers(0, 256, size=(55, dim), dtype=np.uint8)

        monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
        idx_cpu, dist_cpu = slimcv.spatial.knn_match(qu, dbu, k=4, metric="hamming")

        monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "vulkan")
        idx_vk, dist_vk = slimcv.spatial.knn_match(qu, dbu, k=4, metric="hamming")

        assert np.array_equal(idx_vk, idx_cpu)
        assert np.array_equal(dist_vk, dist_cpu)


def test_vulkan_stereo_sgm_parity(monkeypatch):
    rng = np.random.default_rng(404)
    left = rng.integers(0, 256, size=(36, 52), dtype=np.uint8)
    right = np.roll(left, shift=-5, axis=1)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    disp_cpu = slimcv.calib3d.stereo_sgm(
        left, right, num_disparities=16, census_radius=1, speckle_window_size=0
    )

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "vulkan")
    disp_vk = slimcv.calib3d.stereo_sgm(
        left, right, num_disparities=16, census_radius=1, speckle_window_size=0
    )

    assert np.array_equal(disp_vk, disp_cpu)


def test_vulkan_poisson_blend_parity(monkeypatch):
    h, w = 48, 48
    yy, xx = np.mgrid[:h, :w]
    src = (100.0 + 0.8 * xx + 0.4 * yy)[..., None].astype(np.float64)
    dst = np.full((h, w, 1), 25.0, dtype=np.float64)
    mask = ((yy - 24) ** 2 + (xx - 24) ** 2 <= 12 ** 2).astype(np.uint8) * 255

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    out_cpu = slimcv.restoration.poisson_blend(src, dst, mask, center=(24, 24), method="normal")

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "vulkan")
    out_vk = slimcv.restoration.poisson_blend(src, dst, mask, center=(24, 24), method="normal")

    assert np.allclose(out_vk, out_cpu, atol=1e-8)
